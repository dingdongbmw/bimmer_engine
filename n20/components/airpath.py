"""N20B20O0 charge-air path physics (Phase 2).

Filter -> MAF -> turbo compressor -> intercooler -> charge pipe (T-MAP pvd_w)
-> throttle body -> intake manifold (MAP ps_w) -> cylinder gas exchange ->
exhaust header node (turbine inlet). EWG duty sets boost target, DV recirculates.

Implements n20/components/INTERFACE.md. stdlib+math only.
"""
from __future__ import annotations

import math

P_ATM = 101325.0
R_GAS = 287.0
GAMMA = 1.4
CP_AIR = 1005.0
BORE = 0.084
STROKE = 0.0901
ROD = 0.1434
AB = math.pi * BORE ** 2 / 4.0

# --- characteristic curves -------------------------------------------------
CURVES = {
    # EWG duty -> boost target (charge-pipe abs pressure, Pa)
    "wg_target": [(0.0, 1.00e5), (0.35, 1.30e5), (0.50, 1.60e5),
                  (0.80, 2.10e5), (1.00, 2.40e5)],
    # vehicle speed km/h -> intercooler effectiveness
    "ic_eps": [(0.0, 0.55), (30.0, 0.72), (80.0, 0.82), (160.0, 0.87)],
    # throttle angle deg -> effective area m^2
    "tb_area": [(0.0, 15e-6), (5.0, 250e-6), (10.0, 420e-6), (30.0, 900e-6),
                (60.0, 1350e-6), (90.0, 1600e-6)],
}

FIRING_OFFSETS = (0.0, 540.0, 180.0, 360.0)  # cyl 1-3-4-2 power-stroke start CA


def interp(table, x):
    if x <= table[0][0]:
        return table[0][1]
    if x >= table[-1][0]:
        return table[-1][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return table[-1][1]


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class AirPath:
    name = "airpath"
    inputs = ["theta_ca_deg", "rpm", "T_amb", "v_veh", "wg_duty",
              "throttle_angle_deg", "area_in_cyl", "area_ex_cyl",
              "p_cyl", "T_exh_port", "dp_cat"]
    outputs = ["p_charge_pipe", "T_charge_pipe", "p_manifold", "T_manifold",
               "m_dot_maf", "mdot_maf_electrical", "turbo_speed", "pr_comp",
               "wg_flow_frac", "dv_open", "m_air_cyl", "mdot_cyl_total",
               "p_filt_in", "p_exh_manifold", "mdot_exh", "T_turb_out",
               "P_turbine", "P_comp"]

    V_PIPE = 1.6e-3   # charge pipe volume m^3
    V_MAN = 4.5e-3    # intake manifold volume m^3
    V_HDR = 0.40e-3   # exhaust header volume m^3
    J_TURBO = 1.2e-4  # turbo rotor inertia kg m^2

    def __init__(self, params=None):
        p = params or {}
        self.wg_curve = p.get("wg_target", CURVES["wg_target"])
        self.ic_curve = p.get("ic_eps", CURVES["ic_eps"])
        self.tb_curve = p.get("tb_area", CURVES["tb_area"])
        self.reset()

    def reset(self):
        self.p_pipe = P_ATM
        self.T_pipe = 293.0
        self.p_man = P_ATM
        self.T_man = 293.0
        self.p_hdr = P_ATM + 2000.0
        self.mdot_exh_s = 0.0
        self.N_turbo = 1000.0        # rad/s
        self.maf_true = 0.0
        self.wg_frac = 0.0
        self.dv_state = 0.0
        self.m_air = [0.0] * 4
        self.in_take = [False] * 4
        self.prev_phi = [0.0] * 4
        self.prev_theta = 0.0
        # last outputs for convenience
        self.pr_comp = 1.0
        self.mdot_pipe_in = 0.0
        self.mdot_throttle = 0.0
        self.mdot_turb = 0.0
        self.mdot_cyl = 0.0
        self.P_comp = 0.0
        self.P_turb = 0.0
        self.T_comp_out = 293.0

    # --- flow helpers ------------------------------------------------------
    def _orifice(self, area, p_up, T_up, p_dn):
        """Subsonic/choked orifice mass flow kg/s (Cd 0.68)."""
        if area <= 0.0 or p_up <= p_dn:
            return 0.0
        T_up = max(T_up, 250.0)
        pr = max(p_dn / p_up, 1e-3)
        if pr < 0.528:
            m = 0.68 * area * p_up * math.sqrt(GAMMA / (R_GAS * T_up)) \
                * (2.0 / (GAMMA + 1.0)) ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0)))
        else:
            term = (pr ** (2.0 / GAMMA) - pr ** ((GAMMA + 1.0) / GAMMA)) \
                / (1.0 - 1.0 / GAMMA)
            m = 0.68 * area * p_up * math.sqrt(2.0 / (R_GAS * T_up)) * math.sqrt(max(term, 0.0))
        return max(m, 0.0)

    def step(self, dt, u):
        theta = u["theta_ca_deg"] % 720.0
        rpm = max(u["rpm"], 0.0)
        T_amb = u.get("T_amb", 293.0)
        v_veh = u.get("v_veh", 0.0) * 3.6  # m/s -> km/h for curve
        wg_duty = _clip(u.get("wg_duty", 0.0), 0.0, 1.0)
        tb_ang = _clip(u.get("throttle_angle_deg", 0.0), 0.0, 90.0)
        a_in = u.get("area_in_cyl", [0.0] * 4)
        a_ex = u.get("area_ex_cyl", [0.0] * 4)
        p_cyl = u.get("p_cyl", [P_ATM] * 4)
        T_port = u.get("T_exh_port", [700.0] * 4)
        dp_cat = max(u.get("dp_cat", 0.0), 0.0)

        # ---- cylinder gas exchange (cycle-wrap trapped-mass reset) ---------
        mdot_cyl_in = 0.0
        mdot_cyl_out = 0.0
        for i in range(4):
            off = FIRING_OFFSETS[i]
            # match valvetrain convention: intake window at theta-off 360..540
            phi = (theta - off - 360.0) % 720.0
            if phi < self.prev_phi[i]:            # wrapped into new cycle (IVO)
                self.m_air[i] = 0.0
            self.prev_phi[i] = phi
            taking = a_in[i] > 1e-7
            self.in_take[i] = taking
            if taking and self.p_man > p_cyl[i]:
                # piston pumping keeps in-cylinder ~10% below manifold during intake
                p_dn = min(p_cyl[i], self.p_man * 0.90)
                m = self._orifice(a_in[i], self.p_man, self.T_man, p_dn)
                # cap by piston displacement (cylinder cannot inhale faster than swept)
                om = rpm * 2.0 * math.pi / 60.0
                th = math.radians(phi)
                v_pos = (STROKE / 2.0) * om * (math.sin(th)
                        + (STROKE / (2.0 * ROD)) * math.sin(2.0 * th))
                rho_man = self.p_man / (R_GAS * self.T_man)
                m = min(m, max(v_pos, 0.0) * AB * rho_man * 1.15)
                self.m_air[i] += m * dt
                mdot_cyl_in += m
            if a_ex[i] > 1e-7 and p_cyl[i] > self.p_hdr:
                m_ex = self._orifice(a_ex[i], p_cyl[i], max(T_port[i], 400.0),
                                     self.p_hdr) * 0.9
                # cap exhaust by piston displacement too
                om_e = rpm * 2.0 * math.pi / 60.0
                th_e = math.radians(phi)
                v_e = abs((STROKE / 2.0) * om_e * (math.sin(th_e)
                          + (STROKE / (2.0 * ROD)) * math.sin(2.0 * th_e)))
                rho_ex = self.p_hdr / (R_GAS * max(T_port[i], 400.0))
                m_ex = min(m_ex, v_e * AB * rho_ex * 2.5)
                mdot_cyl_out += m_ex
        self.mdot_cyl = mdot_cyl_in
        self.prev_theta = theta

        # ---- throttle ------------------------------------------------------
        a_tb = interp(self.tb_curve, tb_ang)
        self.mdot_throttle = self._orifice(a_tb, self.p_pipe, self.T_pipe, self.p_man)

        # ---- EWG / DV ------------------------------------------------------
        target = interp(self.wg_curve, wg_duty)
        want = _clip((self.p_pipe - target) / 0.3e5, 0.0, 1.0) if self.p_pipe > target else 0.0
        self.wg_frac += (want - self.wg_frac) * min(1.0, dt / 0.04)
        dv_want = 1.0 if (tb_ang < 8.0 and self.p_pipe > self.p_man + 25000.0) else 0.0
        self.dv_state += (dv_want - self.dv_state) * min(1.0, dt / 0.015)
        dv_open = self.dv_state > 0.5

        # ---- compressor demand = throttle flow + fill toward achievable ----
        demand = self.mdot_throttle
        wg_bypass = _clip(self.wg_frac, 0.0, 0.95)
        dv_bypass = self.dv_state * _clip((self.p_pipe - self.p_man) / 0.5e5, 0.0, 0.8)

        # ---- compressor map (speed-driven pressure ratio) ------------------
        pr = 1.0 + 0.9 * (self.N_turbo / 25000.0) ** 2
        pr = _clip(pr, 1.0, 2.9)
        if demand < 0.004:
            pr = max(1.0, pr * 0.5)
        self.pr_comp = pr
        p_ach = max(P_ATM - 300.0, 1e3) * pr          # achievable pipe pressure at this speed
        p_ach = min(p_ach, target + 5000.0)           # EWG clamps boost to target
        fill = _clip((p_ach - self.p_pipe) * 1e-7, -0.06, 0.06)
        demand = self.mdot_throttle + fill
        comp_flow = _clip(demand, 0.0, 0.30)
        self.mdot_pipe_in = comp_flow
        T_in = self.T_pipe if self.p_pipe > P_ATM * 1.05 else T_amb
        eta = 0.70
        T_out = T_in * (1.0 + (pr ** 0.2857 - 1.0) / eta)
        self.T_comp_out = T_out
        self.P_comp = comp_flow * CP_AIR * (T_out - T_in)

        # ---- turbine -------------------------------------------------------
        p_t_in = self.p_hdr
        p_t_out = P_ATM + dp_cat + 3000.0
        pr_t = _clip(p_t_in / max(p_t_out, 1e3), 1.0, 3.0)
        T_t_in = 0.75 * (sum(T_port) / 4.0) + 0.25 * 700.0
        self.mdot_turb = self._orifice(900e-6, p_t_in, T_t_in, p_t_out) * 0.85 \
            * (1.0 - self.wg_frac)          # EWG diverts exhaust around the turbine
        eta_t = 0.62
        self.P_turb = eta_t * self.mdot_turb * CP_AIR * T_t_in \
            * max(1.0 - pr_t ** (-0.2857), 0.0) * 1.35
        if self.N_turbo > 1.0:
            self.N_turbo += (self.P_turb - self.P_comp - 0.02 * self.N_turbo) \
                * dt / (self.J_TURBO * self.N_turbo)   # bearing loss ~ speed²
        self.N_turbo = _clip(self.N_turbo, 1000.0, 250000.0)
        self.T_turb_out = T_t_in * (1.0 - 0.85 * eta_t * (1.0 - pr_t ** (-0.2857)))

        # ---- intercooler + charge pipe ------------------------------------
        eps = interp(self.ic_curve, v_veh)
        T_after_ic = T_out - eps * (T_out - T_amb)
        # pipe mixes toward after-IC temp weighted by flow residence
        pipe_in = comp_flow * (1.0 - 0.85 * dv_bypass)   # DV recirculates around pipe
        mix = _clip(pipe_in * dt / (self.V_PIPE * self.p_pipe / (R_GAS * self.T_pipe) + 1e-9), 0.0, 1.0)
        self.T_pipe += (T_after_ic - self.T_pipe) * mix
        self.T_pipe += (T_amb - self.T_pipe) * min(1.0, dt / 60.0)  # soak
        net_pipe = pipe_in - self.mdot_throttle
        self.p_pipe += net_pipe * R_GAS * self.T_pipe / self.V_PIPE * dt
        self.p_pipe = _clip(self.p_pipe, 5e3, 3.2e5)

        # ---- manifold ------------------------------------------------------
        net_man = self.mdot_throttle - mdot_cyl_in + mdot_cyl_out * 0.0
        self.p_man += net_man * R_GAS * self.T_man / self.V_MAN * dt
        # firing pulsation ripple 0.5%
        ripple = 1.0 + 0.005 * math.sin(math.radians(theta * 2.0))
        self.p_man = _clip(self.p_man, 8e3, 3.0e5)
        self.T_man += (self.T_pipe - self.T_man) * min(1.0, dt / 2.0)

        # ---- header --------------------------------------------------------
        net_hdr = mdot_cyl_out - self.mdot_turb - self.mdot_pipe_in * (wg_bypass + dv_bypass) * 0.0
        self.p_hdr += net_hdr * R_GAS * 650.0 / self.V_HDR * dt
        self.p_hdr = _clip(self.p_hdr, P_ATM, 4.5e5)
        # cycle-averaged exhaust flow (cat/turbine respond to mean, not blowdown)
        self.mdot_exh_s += (mdot_cyl_out - self.mdot_exh_s) * min(1.0, dt / 0.03)

        # ---- MAF (upstream of compressor, sees recirc when DV open) -------
        true_flow = self.mdot_pipe_in + (self.mdot_pipe_in * dv_bypass if dv_open else 0.0)
        self.maf_true += (true_flow - self.maf_true) * min(1.0, dt / 0.025)
        err = 0.97 if self.maf_true > 0.10 else 1.0
        self.mdot_maf = self.maf_true * err
        volts = _clip(self.mdot_maf / 0.160 * 5.0, 0.0, 5.0)
        self.mdot_maf_electrical = volts / 5.0 * 0.160

        return {
            "p_charge_pipe": self.p_pipe,
            "T_charge_pipe": self.T_pipe,
            "p_manifold": self.p_man * ripple,
            "T_manifold": self.T_man,
            "m_dot_maf": self.mdot_maf,
            "mdot_maf_electrical": self.mdot_maf_electrical,
            "turbo_speed": self.N_turbo,
            "pr_comp": self.pr_comp,
            "wg_flow_frac": self.wg_frac,
            "dv_open": dv_open,
            "m_air_cyl": list(self.m_air),
            "mdot_cyl_total": mdot_cyl_in,
            "p_filt_in": P_ATM - (0.4e5 * self.mdot_maf + 3.0e7 * self.mdot_maf ** 2),
            "p_exh_manifold": self.p_hdr,
            "mdot_exh": self.mdot_exh_s,
            "T_turb_out": self.T_turb_out,
            "P_turbine": self.P_turb,
            "P_comp": self.P_comp,
        }

    def snapshot(self):
        return {"p_pipe": self.p_pipe, "T_pipe": self.T_pipe, "p_man": self.p_man,
                "T_man": self.T_man, "p_hdr": self.p_hdr, "N_turbo": self.N_turbo,
                "maf": self.maf_true, "wg": self.wg_frac, "dv": self.dv_state,
                "m_air": list(self.m_air)}


Component = AirPath

if __name__ == "__main__":
    ap = AirPath()
    dt = 0.002
    theta = 0.0
    rpm = 750.0
    ok = []

    def run(t_sim, throttle, wg, a_in, a_ex, p_cyls, ramp_to=None):
        global theta, rpm
        out = {}
        n = int(t_sim / dt)
        for k in range(n):
            if ramp_to is not None:
                rpm += (ramp_to - rpm) * 0.004
            theta = (theta + rpm * 6.0 * dt) % 720.0
            out = ap.step(dt, {"theta_ca_deg": theta, "rpm": rpm, "T_amb": 293.0,
                                "v_veh": 0.0, "wg_duty": wg, "throttle_angle_deg": throttle,
                                "area_in_cyl": [a_in] * 4, "area_ex_cyl": [a_ex] * 4,
                                "p_cyl": list(p_cyls), "T_exh_port": [900.0] * 4,
                                "dp_cat": 3000.0})
        return out

    # phase 1: idle (small valve areas -> Valvetronic throttling)
    o1 = run(2.0, 7.0, 0.0, 250e-6, 30e-6, [92000.0] * 4)
    ok.append(("idle p_man 800-1050 hPa", 80000 <= o1["p_manifold"] <= 105000,
               round(o1["p_manifold"] / 100, 1)))
    # phase 2: WOT ramp to 3000 rpm (cyl1 intake, cyl3 on power/exhaust ~3.5 bar)
    ap.N_turbo = 26000.0
    o2 = run(2.0, 90.0, 0.8, 500e-6, 600e-6,
             [90000.0, 250000.0, 350000.0, 250000.0], ramp_to=3000.0)
    ok.append(("WOT p_pipe > 1.25 bar", o2["p_charge_pipe"] > 125000,
               round(o2["p_charge_pipe"] / 1000, 2)))
    ok.append(("turbo > 12k rad/s", o2["turbo_speed"] > 12000,
               int(o2["turbo_speed"])))
    # phase 3: snap close -> DV opens, pipe decays
    o3 = run(0.3, 0.0, 0.0, 250e-6, 30e-6,
             [90000.0, 200000.0, 250000.0, 200000.0])
    ok.append(("DV open after close", o3["dv_open"], o3["dv_open"]))
    ok.append(("pipe decays", o3["p_charge_pipe"] < o2["p_charge_pipe"],
               round(o3["p_charge_pipe"] / 1000, 2)))
    # intercooler speed effect
    ap2 = AirPath()
    ap2.N_turbo = 30000.0
    base = None
    for spd in (0.0, 30.0):
        a = AirPath()
        a.N_turbo = 30000.0
        t = 0.0
        for _ in range(500):
            t = (t + 3000 * 6 * dt) % 720
            r = a.step(dt, {"theta_ca_deg": t, "rpm": 3000, "T_amb": 293.0, "v_veh": spd,
                            "wg_duty": 0.8, "throttle_angle_deg": 90,
                            "area_in_cyl": [500e-6] * 4, "area_ex_cyl": [400e-6] * 4,
                            "p_cyl": [150000] * 4, "T_exh_port": [950.0] * 4,
                            "dp_cat": 20000.0})
        if spd == 0.0:
            base = r["T_charge_pipe"]
        else:
            ok.append(("IC cools >=10K @30m/s", base - r["T_charge_pipe"] >= 10.0,
                       round(base - r["T_charge_pipe"], 1)))

    fails = [t for t in ok if not t[1]]
    for t, p, v in ok:
        print(f"  {'PASS' if p else 'FAIL'}  {t}: {v}")
    print("AIRPATH SELF-TEST:", "PASS" if not fails else f"FAIL ({len(fails)})")
    raise SystemExit(0 if not fails else 1)
