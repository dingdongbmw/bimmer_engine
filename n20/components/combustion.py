"""N20B20O0 fuel system + Wiebe combustion + catalytic converter + O2 sensors (Phase 2).

HPFP/rail, HDEV5 injectors, per-cylinder pressure ODE (slider-crank V(theta)),
knock, cat backpressure + light-off, LSU4.9 wideband + downstream narrowband,
raw emissions. Implements n20/components/INTERFACE.md. stdlib+math only.
"""
from __future__ import annotations

import math

FIRING_OFFSETS = (0.0, 540.0, 180.0, 360.0)  # cyl 1-3-4-2 power-stroke start CA
BORE = 0.084
STROKE = 0.0901
ROD = 0.1434
VC = 55.5e-6            # clearance volume (matches cranktrain.py)
AB = math.pi * BORE ** 2 / 4.0
LHV = 44.0e6            # J/kg gasoline
STOICH = 14.7
R_AIR = 287.0
P_ATM_ = 101325.0

CURVES = {
    # load_norm 0..1 -> rail target Pa
    "rail_target": [(0.0, 5.0e6), (0.15, 5.5e6), (0.35, 10.0e6),
                    (0.70, 15.0e6), (1.0, 20.0e6)],
    # rpm -> spark advance deg BTDC (MBT-ish)
    "spark": [(750, 14.0), (2000, 22.0), (4000, 28.0), (6500, 30.0)],
    # cat T degC -> conversion efficiency (HC/CO)
    "cat_eff": [(250, 0.0), (280, 0.50), (400, 0.85), (550, 0.98), (1000, 0.98)],
}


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


def cyl_volume(phi_deg):
    """Volume m^3 at local cycle angle phi (0 = TDC firing)."""
    th = math.radians(phi_deg)
    x = (STROKE / 2) * (1 - math.cos(th)) + \
        ROD - math.sqrt(ROD ** 2 - ((STROKE / 2) * math.sin(th)) ** 2)
    return VC + AB * x


class Combustion:
    name = "combustion"
    inputs = ["theta_ca_deg", "rpm", "m_air_cyl", "p_manifold", "T_manifold",
              "lambda_target", "load_norm", "mdot_exh", "T_exh_port"]
    outputs = ["p_cyl", "burn_rate", "burn_frac", "mf_fuel_cyl", "lambda_mix",
               "p_rail", "rail_target", "hpfp_flow", "inj_pw", "T_exh_pre_cat",
               "T_cat", "T_exh_post_cat", "dp_cat", "lam_up_wbs", "up_ipk_mA",
               "V_down_nbo", "nox_mg_s", "hc_mg_s", "co_g_s", "fadc_knock_raw",
               "knock_intensity", "knock_retard_deg", "P_indicated",
               "tau_gas_combust", "Q_cool_total", "T_peak_cyl"]

    def __init__(self, params=None):
        p = params or {}
        self.rail_curve = p.get("rail_target", CURVES["rail_target"])
        self.spark_curve = p.get("spark", CURVES["spark"])
        self.cat_curve = p.get("cat_eff", CURVES["cat_eff"])
        self.reset()

    def reset(self):
        self.p_cyl = [P_ATM_] * 4
        self.p_rail = 5.0e6
        self.T_cat = 293.0
        self.T_pre = 400.0
        self.burn = [0.0] * 4
        self.burn_rate = [0.0] * 4
        self.mf = [0.0] * 4
        self.mf_latched = [0.0] * 4
        self.m_air_latched = [0.0] * 4
        self.film = [0.0] * 4
        self.prev_phi = [None] * 4
        self.T_peak = [400.0] * 4
        self.P_ind = 0.0
        self.P_ind_cycle = [0.0] * 4
        self.ivc_done = [False] * 4
        self.knock_retard = 0.0
        self.knock_int = 120.0
        self.lam_up = 1.0
        self.v_down = 0.45
        self.T_pre_s = 400.0
        self.pw = [0.0] * 4
        self.hpfp = 0.0
        self.emis = (0.0, 0.0, 0.0)

    def step(self, dt, u):
        theta = u["theta_ca_deg"] % 720.0
        rpm = max(u["rpm"], 0.0)
        m_air = u.get("m_air_cyl", [0.0] * 4)
        p_man = u.get("p_manifold", P_ATM_)
        T_man = u.get("T_manifold", 293.0)
        lam_t = u.get("lambda_target", 1.0)
        load = _clip(u.get("load_norm", 0.0), 0.0, 1.0)
        mdot_exh = max(u.get("mdot_exh", 0.0), 0.0)
        T_port = u.get("T_exh_port", [700.0] * 4)

        # ---- fuel rail + injection ----------------------------------------
        rail_t_ov = u.get("rail_target_pa")
        if rail_t_ov is not None and rail_t_ov > 0.0:
            rail_t = _clip(float(rail_t_ov), 1.0e6, 25.0e6)
        else:
            rail_t = interp(self.rail_curve, load)
        cycle_t = 0.1 if rpm < 60 else 120.0 / rpm
        mf_cmd_ov = u.get("mf_fuel_cmd_kg")
        inj_pw_ov = u.get("inj_pw_s")
        direct_fuel = False
        if mf_cmd_ov is not None:
            if isinstance(mf_cmd_ov, (list, tuple)):
                mf_tgt = [max(float(mf_cmd_ov[i]), 0.0) for i in range(4)]
            else:
                v = max(float(mf_cmd_ov), 0.0)
                mf_tgt = [v] * 4
            direct_fuel = True
        elif inj_pw_ov is not None:
            if isinstance(inj_pw_ov, (list, tuple)):
                pw_list = [float(inj_pw_ov[i]) for i in range(4)]
            else:
                pw_list = [float(inj_pw_ov)] * 4
            if any(p > 0.0 for p in pw_list):
                rail_scale = math.sqrt(max(self.p_rail, 1e6) / 5e6)
                mf_tgt = [
                    max(p - 0.25e-3, 0.0) * rail_scale / 280.0 if p > 0.0 else 0.0
                    for p in pw_list
                ]
                direct_fuel = True
            else:
                mf_tgt = [m_air[i] / max(lam_t, 0.6) / STOICH for i in range(4)]
        else:
            mf_tgt = [m_air[i] / max(lam_t, 0.6) / STOICH for i in range(4)]
        for i in range(4):
            self.film[i] += (0.15 * (mf_tgt[i] - self.mf[i]) - self.film[i]) * min(1.0, dt / 0.06)
            # latch fueling to the trapped charge at IVC (ivc_done set in ODE loop
            # of the PREVIOUS step once the intake window completed)
            src = self.mf_latched[i] if self.ivc_done[i] else mf_tgt[i]
            self.mf[i] = max(src - self.film[i], 0.0)
        inj_vdot = sum(self.mf) / cycle_t / 800.0  # m3/s of fuel (rho ~800)
        hpfp_max = 0.55e-6 * rpm / 120.0
        duty = _clip(0.12 + inj_vdot / max(hpfp_max, 1e-9)
                     + (rail_t - self.p_rail) * 2e-7, 0.0, 1.0)
        self.hpfp = hpfp_max * _clip(1.25 * duty - 0.15, 0.0, 1.0)
        dp = (self.hpfp - inj_vdot) * 1e9 / 20e-6
        self.p_rail = _clip(self.p_rail + dp * dt / 6.0, 1.0e6, 25e6)
        self.pw = [clip_pw(0.25e-3 + m * 1e6 * 0.28e-3 / math.sqrt(max(self.p_rail, 1e6) / 5e6))
                   for m in self.mf]
        lam_mix = [self.m_air_latched[i] / (self.mf_latched[i] * STOICH)
                    if self.mf_latched[i] > 1e-9 else 1.5 for i in range(4)]
        tot_mf = sum(self.mf_latched)
        lam_avg = (sum(self.m_air_latched) / (STOICH * tot_mf)) if tot_mf > 1e-12 else 1.0

        # ---- spark ----------------------------------------------------------
        spark_ov = u.get("spark_adv_deg")
        if spark_ov is not None:
            if isinstance(spark_ov, (list, tuple)):
                adv_cyl = [_clip(float(spark_ov[i]) - self.knock_retard, -10.0, 50.0) for i in range(4)]
            else:
                a_val = _clip(float(spark_ov) - self.knock_retard, -10.0, 50.0)
                adv_cyl = [a_val] * 4
            adv = sum(adv_cyl) / 4.0
        else:
            adv = interp(self.spark_curve, rpm) - 20.0 * max(lam_avg - 1.0, 0.0) - self.knock_retard
            adv = _clip(adv, 5.0, 35.0)
            adv_cyl = [adv] * 4

        # ---- per-cyl pressure ODE (CA-substepped <= 2 deg) ------------------
        dtheta_tot = max(rpm * 6.0 * dt, 0.05)
        nsub = max(1, min(60, int(dtheta_tot / 2.0) + 1))
        sub = dtheta_tot / nsub
        dt_sub = dt / nsub
        burn_dur = 55.0 - 30.0 * load
        P_fuel = 0.0
        rate_sum = [0.0] * 4
        for k in range(nsub):
            th_k = (theta - dtheta_tot + sub * (k + 1)) % 720.0
            for i in range(4):
                dxb = 0.0
                off = FIRING_OFFSETS[i]
                # cycle angle with intake at phi 0..180 (valvetrain phases intake
                # window at theta-off 360..540, power stroke at theta-off 0..180)
                phi = (th_k - off - 360.0) % 720.0
                pphi = self.prev_phi[i]
                V = cyl_volume(phi)
                if pphi is not None and pphi > phi:  # wrapped: new cycle
                    self.burn[i] = 0.0
                    self.ivc_done[i] = False
                    self.P_ind_cycle[i] = 0.0
                self.prev_phi[i] = phi

                if phi < 180.0:                      # intake: in-cyl pressure
                    m0 = m_air[i] + self.mf[i]       # follows actual filling so
                    self.p_cyl[i] = _clip(m0 * R_AIR * T_man / max(V, VC), 5e3, p_man)
                    self.T_peak[i] = 400.0           # pumping loss is real
                elif not self.ivc_done[i]:
                    self.ivc_done[i] = True          # IVC trap state
                    m = m_air[i] + self.mf[i]
                    if direct_fuel:
                        self.mf_latched[i] = mf_tgt[i]
                    else:
                        self.mf_latched[i] = m_air[i] / max(lam_t, 0.6) / STOICH
                    self.m_air_latched[i] = m_air[i]
                    if m < 2e-7:                     # empty cylinder (misfire/crank)
                        self.p_cyl[i] = p_man * 0.95
                    else:
                        self.p_cyl[i] = _clip(m * R_AIR * T_man / max(V, VC * 0.5),
                                              5e3, 3e5)
                    self.T_peak[i] = T_man
                elif phi >= 540.0:                   # exhaust blowdown
                    tgt = max(P_ATM_ + 3500.0, p_man * 1.02)
                    self.p_cyl[i] += (tgt - self.p_cyl[i]) * min(1.0, dt_sub / 0.006)
                else:                                # compression + power
                    ign = 360.0 - adv_cyl[i]
                    m = m_air[i] + self.mf[i]
                    if m < 2e-7:                     # empty cylinder: no closed-system
                        self.p_cyl[i] = p_man * (0.97 if phi < 360.0 else 1.03)
                        continue                     # work (kills wall-heat Stirling)
                    if phi >= ign and self.burn[i] < 1.0:
                        xb_old = self.burn[i]
                        arg = (phi - ign) / max(burn_dur, 1e-3)
                        xb = 1.0 - math.exp(-5.0 * min(arg, 3.0) ** 3) if arg > 0 else 0.0
                        dxb = max(xb - xb_old, 0.0)
                        self.burn[i] = xb
                    m = m_air[i] + self.mf[i]
                    gam = 1.32
                    dV = V - cyl_volume(phi - sub) if pphi is not None and pphi < phi else 0.0
                    Tg = self.p_cyl[i] * V / max(m * R_AIR, 1e-9)
                    Tg = min(max(Tg, 300.0), 3000.0)
                    sm = rpm * 2.0 * STROKE / 60.0
                    hA = 130.0 * (self.p_cyl[i] / 1e5) ** 0.8 * max(Tg, 300.0) ** -0.55 \
                         * (0.0086 + 2.28 * sm) * (math.pi * BORE * (V / AB + STROKE))
                    Qb = self.mf[i] * LHV * dxb * 0.92
                    Qw = hA * (Tg - 420.0) * dt_sub
                    dp = (gam - 1.0) * (Qb - Qw) / V - (gam - 1.0) * self.p_cyl[i] * dV / V \
                        - 0.0002 * self.p_cyl[i] * (1 if (phi > 360.0 and self.p_cyl[i] > 25e5) else 0.0)
                    self.p_cyl[i] = _clip(self.p_cyl[i] + dp, 5e3, 2.5e7)
                    self.T_peak[i] = max(self.T_peak[i], Tg)
                    if phi > 360.0:
                        self.P_ind_cycle[i] += max(self.p_cyl[i] * dV, 0.0)
                    rate_sum[i] += self.mf[i] * LHV * dxb * 0.92 / max(dt_sub, 1e-6)
                self.burn_rate[i] = rate_sum[i] / nsub

        # fuel thermal power: (fuel per engine cycle) * LHV * (cycles/s = rpm/120)
        P_fuel = sum(self.mf) * LHV * (rpm / 120.0)
        omega = rpm * 2.0 * math.pi / 60.0
        self.P_ind += (sum(self.P_ind_cycle) / max(cycle_t, 1e-3) - self.P_ind) * min(1.0, dt / 0.5)
        tau_comb = self.P_ind / max(omega, 1.0)

        # ---- knock -----------------------------------------------------------
        mbt = interp(self.spark_curve, rpm)
        over = max(adv + self.knock_retard - mbt, 0.0)
        want = 120.0 + 400.0 * _clip(over / 10.0, 0.0, 1.0) * load * \
            _clip((T_man - 300.0) / 40.0 + 1.0, 0.0, 1.6)
        self.knock_int += (want - self.knock_int) * min(1.0, dt / 0.05)
        if self.knock_int > 300.0:
            self.knock_retard = max(self.knock_retard - 0.5 * dt * (self.knock_int - 300.0) / 100.0, -10.0)
        else:
            self.knock_retard = min(self.knock_retard + 0.8 * dt, 0.0)

        # ---- cat + O2 + emissions -------------------------------------------
        self.T_pre_s += ((0.75 * (sum(T_port) / 4.0) + 0.25 * 700.0) - self.T_pre_s) * min(1.0, dt / 0.3)
        eff = interp(self.cat_curve, self.T_cat - 273.15)
        hc_raw = 0.0015 * (1.2 - load) + 0.0002
        co_raw = 0.02 * max(1.02 - lam_avg, 0.0) + 0.002
        nox_raw = 0.02 * load * math.exp(min((self.T_peak[0] - 2400.0) / 300.0, 2.0))
        rxn = (hc_raw + co_raw) * eff * 3.0e6 * 1e-3 * 1000.0  # J/s (approx ΔH 45 MJ/kg CO/HC)
        q_conv = mdot_exh * 1090.0 * (self.T_pre_s - self.T_cat)
        self.T_cat += (q_conv + rxn - 25.0 * (self.T_cat - 293.0)) / 800.0 * dt
        self.T_cat = max(self.T_cat, 293.0)
        dp_cat = min(7.0e5 * max(mdot_exh, 1e-4) ** 1.85 * (700.0 / self.T_cat) ** 0.5 * \
            _clip(self.T_cat / 700.0, 0.35, 1.0), 90e3) if mdot_exh > 1e-4 else 0.0
        self.lam_up += (lam_avg - self.lam_up) * min(1.0, dt / 0.045)
        if self.T_cat > 573.0:
            v_want = 0.1 + 0.8 * _clip((1.02 - self.lam_up) * 8.0, 0.0, 1.0)
        else:
            v_want = 0.45
        self.v_down += (v_want - self.v_down) * min(1.0, dt / 0.12)

        return {
            "p_cyl": list(self.p_cyl),
            "burn_rate": list(self.burn_rate),
            "burn_frac": list(self.burn),
            "mf_fuel_cyl": list(self.mf),
            "lambda_mix": lam_mix,
            "p_rail": self.p_rail,
            "rail_target": rail_t,
            "hpfp_flow": self.hpfp,
            "inj_pw": list(self.pw),
            "T_exh_pre_cat": self.T_pre_s,
            "T_cat": self.T_cat,
            "T_exh_post_cat": self.T_pre_s + 40.0 * eff,
            "dp_cat": dp_cat,
            "lam_up_wbs": self.lam_up,
            "up_ipk_mA": (1.50 - self.lam_up) * 1000.0,
            "V_down_nbo": self.v_down,
            "nox_mg_s": nox_raw * (1.0 - interp(self.cat_curve, self.T_cat - 273.15 - 100.0)) * 1e3,
            "hc_mg_s": hc_raw * (1.0 - eff) * 1e3,
            "co_g_s": co_raw * (1.0 - eff),
            "fadc_knock_raw": int(_clip(self.knock_int, 0, 4095)),
            "knock_intensity": self.knock_int,
            "knock_retard_deg": self.knock_retard,
            "spark_adv_deg": adv,
            "P_indicated": self.P_ind,
            "tau_gas_combust": tau_comb,
            "Q_cool_total": 0.25 * P_fuel + 4200.0 * (1.0 if rpm > 200 else 0.0),
            "T_peak_cyl": list(self.T_peak),
        }

    def snapshot(self):
        return {"p_cyl": list(self.p_cyl), "p_rail": self.p_rail, "T_cat": self.T_cat,
                "burn": list(self.burn), "knock_retard": self.knock_retard}


def clip_pw(pw):
    return _clip(pw, 0.25e-3, 14e-3)


Component = Combustion

if __name__ == "__main__":
    cb = Combustion()
    dt = 0.002
    theta = 0.0
    rpm = 750.0
    checks = []
    peak_idle = 0.0
    peak_wot = 0.0

    def run(t_sim, m_air, lam, load, mdot, ramp_to=None):
        global theta, rpm, peak_idle, peak_wot
        out = {}
        for _ in range(int(t_sim / dt)):
            if ramp_to is not None:
                rpm += (ramp_to - rpm) * 0.005
            theta = (theta + rpm * 6.0 * dt) % 720.0
            out = cb.step(dt, {"theta_ca_deg": theta, "rpm": rpm,
                               "m_air_cyl": [m_air] * 4, "p_manifold": 95000.0,
                               "T_manifold": 320.0, "lambda_target": lam,
                               "load_norm": load, "mdot_exh": mdot,
                               "T_exh_port": [850.0] * 4})
            pk = max(out["p_cyl"])
            if load < 0.5:
                peak_idle = max(peak_idle, pk)
            else:
                peak_wot = max(peak_wot, pk)
        return out

    o1 = run(3.0, 147.0e-6, 1.0, 0.05, 0.004)
    checks.append(("idle peak p 8..30 bar", 8e5 <= peak_idle <= 30e5, round(peak_idle / 1e5, 1)))
    checks.append(("idle lambda 0.95-1.05", 0.95 <= o1["lam_up_wbs"] <= 1.05, round(o1["lam_up_wbs"], 3)))
    checks.append(("rail 4.5-7.5 MPa", 4.5e6 <= o1["p_rail"] <= 7.5e6, round(o1["p_rail"] / 1e6, 2)))
    checks.append(("T_cat rising >299K", o1["T_cat"] > 299.0, round(o1["T_cat"], 1)))
    checks.append(("P_ind 2-15 kW", 2e3 <= o1["P_indicated"] <= 15e3, round(o1["P_indicated"] / 1e3, 1)))
    cb.T_cat = 700.0  # pre-warmed cat for downstream O2 check
    o2 = run(1.5, 400.0e-6, 0.85, 1.0, 0.15, ramp_to=3000.0)
    checks.append(("WOT peak p 60..170 bar", 60e5 <= peak_wot <= 170e5, round(peak_wot / 1e5, 1)))
    checks.append(("dp_cat > 20 kPa", o2["dp_cat"] > 20e3, round(o2["dp_cat"] / 1e3, 1)))
    checks.append(("downstream O2 rich >0.7", o2["V_down_nbo"] > 0.7, round(o2["V_down_nbo"], 2)))
    checks.append(("rail WOT 15-21 MPa", 15e6 <= o2["p_rail"] <= 21e6, round(o2["p_rail"] / 1e6, 2)))

    fails = [c for c in checks if not c[1]]
    for t, p, v in checks:
        print(f"  {'PASS' if p else 'FAIL'}  {t}: {v}")
    print("COMBUSTION SELF-TEST:", "PASS" if not fails else f"FAIL ({len(fails)})")
    raise SystemExit(0 if not fails else 1)
