#!/usr/bin/env python3
"""N20B20O0 valvetrain physics: camshafts, Valvetronic
eccentric shaft, VANOS phase actuators, valve areas, cam sensors, IGR estimate.

Implements the component contract in INTERFACE.md:
  class Valvetrain with name/inputs/outputs/__init__(params)/reset()/step(dt,u)/snapshot()

Physics (per task sheet):
  * Cam lift tables, cosine flanks, 241 pts each (>=73 required), sampled in cam-deg
    offset from event center; linear clamped interp.  Intake: peak 9.525 mm,
    duration 240 cam-deg.  Exhaust: peak 9.0 mm, EVO 46 deg BBDC -> event
    CA 134..376 (EVC 16 ATDC), center 127.5 cam-deg, half 60.5 cam-deg.
  * Valvetronic decoupler: eccentric shaft angle 0deg -> 0.3 mm min cycle-max lift,
    64deg -> 9.9 mm, monotone; vvt_lift_mm = cycle max intake lift.
  * VANOS intake + exhaust, 2nd order: J=4.5e-4 kg*m^2, oil torque
    A=1.4e-4 m^2 * dp * r=0.016 m, stops intake [-24,35] / exhaust [-20,44] deg,
    Coulomb friction 0.8 N*m, return springs to default 0deg, spool lag tau=8 ms,
    duty 0.5 = hold, dp scaled by input p_oil (gain 10, capped 4 MPa) and damped
    (c=1.1 N*m*s/rad, vane damping) so travel takes ~0.15-0.2 s like a real VANOS.
  * Eccentric motor: J=2.2e-5 kg*m^2, +/-0.055 N*m at full duty, friction
    0.012 N*m, stops 0/64 deg; viscous governor c_e=0.027 N*m*s/rad chosen so
    0 -> 64 deg full travel ~= 0.7 s as specified (Coulomb-only would do it in
    50 ms, which contradicts the 0.7 s figure; damping resolves it).
  * Cam sensors: theta_cam = 0.5*theta_ca + vanos_angle; 4-window disk -> edge
    period = 90 cam-deg / cam speed, emitted as cam_in_edge_us / cam_ex_edge_us.
  * Valve curtain areas A = pi*d*sin(45deg)*lift, d_in=30.5 mm, d_ex=27.5 mm,
    2+2 valves per cyl, cylinders phased per firing order 1-3-4-2 (power stroke
    starts 0/180/540/360 deg CA for cyl 1/3/4/2, i.e. list offsets
    [0,360,180,540]); closed floor 0.5 mm^2 per cylinder group.
  * internal_egr_frac: overlap integral of the two lifts, driven by
    dp = p_exh_back - p_manifold, first-order filtered, clamped to [0, 0.25].

CA convention (INTERFACE.md): theta 0..720, 0 = cyl1 TDC firing; cyl1 intake
stroke is 360..540, so the intake event (peak at 480 CA, +/-120 cam-deg =
+/-240 CA) spans 240..720 CA; the exhaust event spans 134..376 CA (EVO 46 BBDC,
EVC 16 ATDC).  lift_in/lift_ex follow INTERFACE.md and are in METERS; the
millimetre lists are exported alongside as lift_in_mm / lift_ex_mm and
vvt_lift_mm because the task sheet and self-test speak in mm.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def interp(x: float, pts: list[tuple[float, float]]) -> float:
    """Clamped linear interpolation over [(x, y), ...] sorted by x."""
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
    return pts[-1][1]


def _cosine_cam_pts(peak_mm: float, dur_cam_deg: float, n: int = 241) -> list[tuple[float, float]]:
    """Cosine-flank lift table, x = cam-deg offset from event center."""
    half = 0.5 * dur_cam_deg
    pts = []
    for i in range(n):
        d = -half + (2.0 * half) * i / (n - 1)
        pts.append((d, 0.5 * peak_mm * (1.0 + math.cos(math.pi * d / half))))
    return pts


# ---------------------------------------------------------------------------
# module-level characteristic curves (clamped linear interp, INTERFACE.md)
# ---------------------------------------------------------------------------
IN_PEAK_MM = 9.525            # intake peak lift, mechanical cam (ecc at full adv)
IN_DUR_CAM_DEG = 240.0        # intake duration in cam-deg (task sheet)
EX_PEAK_MM = 9.0              # exhaust peak lift
EX_EVO_BBDC_DEG = 46.0        # exhaust opens 46 CA BBDC
EX_EVC_ATDC_DEG = 16.0        # exhaust closes 16 CA ATDC (overlap TDC) -> dur 242 CA
IN_CENTER_CAM_DEG = 240.0     # cyl1 intake peak at CA 480 -> cam 240 deg
EX_CENTER_CAM_DEG = 0.25 * ((180.0 - EX_EVO_BBDC_DEG) + (360.0 + EX_EVC_ATDC_DEG))  # =127.5 cam-deg
EX_HALF_CAM_DEG = 0.25 * ((360.0 + EX_EVC_ATDC_DEG) - (180.0 - EX_EVO_BBDC_DEG))    # =60.5 cam-deg

CURVES = {
    # intake cam: (cam-deg from event center, lift mm)  241 pts cosine flank
    "cam_in_lift": _cosine_cam_pts(IN_PEAK_MM, IN_DUR_CAM_DEG),
    # exhaust cam: (cam-deg from event center, lift mm) 241 pts cosine flank
    "cam_ex_lift": _cosine_cam_pts(EX_PEAK_MM, 2.0 * EX_HALF_CAM_DEG),
    # Valvetronic decoupler: eccentric angle deg -> cycle max intake lift mm (monotone)
    "ecc_to_peak_lift_mm": [(0.0, 0.3), (16.0, 2.7), (32.0, 5.1), (48.0, 7.5), (64.0, 9.9)],
    # VANOS duty (0..1, 0.5 = hold) -> normalized spool position (-1..+1)
    "duty_to_spool": [(0.0, -1.0), (0.5, 0.0), (1.0, 1.0)],
}

# cylinder phasing over the 720 CA cycle, list order = cyl 1..4
# firing 1-3-4-2: cyl i power stroke starts at CA O_i = [0,540,180,360];
# window uses (theta + PHASE) so PHASE = (-O_i) mod 720
PHASE_CA = [0.0, 180.0, 540.0, 360.0]

D2R = math.pi / 180.0


class Valvetrain:
    name = "valvetrain"
    inputs = [
        "theta_ca_deg", "p_oil", "vanos_in_duty", "vanos_ex_duty", "vvt_duty",
        "p_manifold", "p_exh_back", "omega_crank",   # omega optional (finite-diff fallback)
    ]
    outputs = [
        "lift_in", "lift_ex",                        # m, x4 (INTERFACE.md)
        "lift_in_mm", "lift_ex_mm",                  # mm, x4 (task sheet units)
        "area_in_cyl", "area_ex_cyl",                # m2, x4
        "vanos_in_actual_deg", "vanos_ex_actual_deg",
        "vvt_ecc_deg", "vvt_lift_mm",
        "theta_cam_in_deg", "theta_cam_ex_deg",
        "cam_in_edge_us", "cam_ex_edge_us",
        "internal_egr_frac", "rpm_cam",
    ]

    def __init__(self, params: dict | None = None):
        p = params or {}
        # tables (module defaults, overridable with custom point lists)
        self.cam_in_pts = p.get("cam_in_pts", CURVES["cam_in_lift"])
        self.cam_ex_pts = p.get("cam_ex_pts", CURVES["cam_ex_lift"])
        self.ecc_pts = p.get("ecc_pts", CURVES["ecc_to_peak_lift_mm"])
        self.in_center = p.get("in_center_cam_deg", IN_CENTER_CAM_DEG)
        self.in_half = p.get("in_half_cam_deg", 0.5 * IN_DUR_CAM_DEG)
        self.ex_center = p.get("ex_center_cam_deg", EX_CENTER_CAM_DEG)
        self.ex_half = p.get("ex_half_cam_deg", EX_HALF_CAM_DEG)
        # VANOS actuators (intake = index 0, exhaust = index 1)
        self.J_vanos = p.get("vanos_J", 4.5e-4)          # kg*m^2
        self.vanos_A = p.get("vanos_A", 1.4e-4)          # m^2 vane area
        self.vanos_r = p.get("vanos_r", 0.016)           # m vane radius
        self.vanos_tau_oil = p.get("vanos_torque_gain", self.vanos_A * self.vanos_r)  # N*m/Pa
        self.vanos_limits = [
            (p.get("vanos_in_min_deg", -24.0), p.get("vanos_in_max_deg", 35.0)),
            (p.get("vanos_ex_min_deg", -20.0), p.get("vanos_ex_max_deg", 44.0)),
        ]
        self.vanos_defaults = [p.get("vanos_in_default_deg", 0.0),
                               p.get("vanos_ex_default_deg", 0.0)]
        self.vanos_k_spring = p.get("vanos_k_spring", 2.0)     # N*m/rad return spring
        self.vanos_fric = p.get("vanos_friction", 0.8)         # N*m Coulomb
        self.vanos_c_damp = p.get("vanos_damping", 1.1)         # N*m*s/rad vane damping
        self.vanos_spool_tau = p.get("vanos_spool_tau", 8e-3)   # s spool lag
        self.vanos_dp_gain = p.get("vanos_dp_gain", 10.0)       # dp = gain * p_oil * spool
        self.vanos_dp_max = p.get("vanos_dp_max", 4.0e6)        # Pa
        # Valvetronic eccentric shaft + electric motor
        self.J_ecc = p.get("vvt_J", 2.2e-5)                     # kg*m^2
        self.ecc_tau_max = p.get("vvt_torque", 0.055)           # N*m
        self.ecc_fric = p.get("vvt_friction", 0.012)            # N*m Coulomb
        self.ecc_c_damp = p.get("vvt_damping", 0.027)           # N*m*s/rad (0.7 s full travel)
        self.ecc_stop_lo = p.get("vvt_min_deg", 0.0)
        self.ecc_stop_hi = p.get("vvt_max_deg", 64.0)
        # valves
        self.d_in = p.get("d_in_valve_m", 30.5e-3)
        self.d_ex = p.get("d_ex_valve_m", 27.5e-3)
        self.n_valves = p.get("valves_per_cyl_per_side", 2)     # 2 in + 2 ex per cyl
        self.area_floor = p.get("area_floor_m2", 0.5e-6)        # 0.5 mm^2 closed floor
        self.sin45 = math.sin(math.radians(45.0))
        # internal EGR filter
        self.egr_tau = p.get("egr_tau", 0.05)                  # s first-order lag
        self.egr_dp_ref = p.get("egr_dp_ref", 2.0e5)           # Pa
        self.egr_max = p.get("egr_max_frac", 0.25)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.vanos_th = [0.0, 0.0]        # rad cam-to-crank offset
        self.vanos_om = [0.0, 0.0]        # rad/s
        self.vanos_sp = [0.0, 0.0]        # spool pos -1..1
        self.ecc_th = 0.0                 # rad, eccentric angle 0..64 deg
        self.ecc_om = 0.0
        self.egr_frac = 0.0
        self.rpm_cam = 0.0
        self.cam_edge_us = 40000.0        # sane idle value until speed known
        self._th_prev = None
        self._om_lp = 0.0

    # ------------------------------------------------------------- kinematics
    @staticmethod
    def _wrap180(x: float) -> float:
        return (x + 180.0) % 360.0 - 180.0

    def _cam_lift_mm(self, phi_ca: float, center: float, half: float,
                     pts, vanos_deg: float) -> float:
        """Evaluate a cam table at crank position phi_ca (deg) for one cylinder."""
        d = self._wrap180(0.5 * phi_ca - (center + vanos_deg))
        if abs(d) >= half:
            return 0.0
        return interp(d, pts)

    # ---------------------------------------------------------------- VANOS
    def _step_vanos(self, i: int, dt: float, duty: float, p_oil: float):
        cmd = interp(max(0.0, min(1.0, duty)), CURVES["duty_to_spool"])
        self.vanos_sp[i] += (cmd - self.vanos_sp[i]) * min(1.0, dt / self.vanos_spool_tau)
        dp = max(-self.vanos_dp_max, min(self.vanos_dp_max,
                                         self.vanos_sp[i] * self.vanos_dp_gain * p_oil))
        th, om = self.vanos_th[i], self.vanos_om[i]
        tau_ext = (dp * self.vanos_tau_oil
                   - self.vanos_k_spring * (th - self.vanos_defaults[i] * D2R))
        if abs(om) < 1e-3 and abs(tau_ext) <= self.vanos_fric:   # static stick
            om = 0.0
        else:
            sgn = math.copysign(1.0, om) if abs(om) >= 1e-3 else math.copysign(1.0, tau_ext)
            drive = tau_ext - self.vanos_fric * sgn
            # viscous term implicit -> stable at dt=5 ms despite c*dt/J >> 1
            om = (om + drive * dt / self.J_vanos) / (1.0 + self.vanos_c_damp * dt / self.J_vanos)
        th += om * dt
        lo, hi = (a * D2R for a in self.vanos_limits[i])
        if th < lo:
            th, om = lo, max(om, 0.0)
        elif th > hi:
            th, om = hi, min(om, 0.0)
        self.vanos_th[i], self.vanos_om[i] = th, om

    # ---------------------------------------------------------- eccentric
    def _step_ecc(self, dt: float, duty: float):
        cmd = max(-1.0, min(1.0, duty))
        tau_motor = self.ecc_tau_max * cmd
        om = self.ecc_om
        if abs(om) < 1e-3 and abs(tau_motor) <= self.ecc_fric:    # static stick
            om = 0.0
        else:
            sgn = math.copysign(1.0, om) if abs(om) >= 1e-3 else math.copysign(1.0, tau_motor)
            drive = tau_motor - self.ecc_fric * sgn
            om = (om + drive * dt / self.J_ecc) / (1.0 + self.ecc_c_damp * dt / self.J_ecc)
        th = self.ecc_th + om * dt
        lo, hi = self.ecc_stop_lo * D2R, self.ecc_stop_hi * D2R
        if th < lo:
            th, om = lo, max(om, 0.0)
        elif th > hi:
            th, om = hi, min(om, 0.0)
        self.ecc_th, self.ecc_om = th, om

    # ---------------------------------------------------------------- step
    def step(self, dt: float, u: dict) -> dict:
        theta = float(u.get("theta_ca_deg", 0.0)) % 720.0
        p_oil = max(0.0, float(u.get("p_oil", 2.0e5)))
        p_man = float(u.get("p_manifold", 1.013e5))
        p_exh = float(u.get("p_exh_back", 1.05e5))

        # crank speed: use bus omega_crank if present, else finite-diff theta
        om_bus = u.get("omega_crank", None)
        if om_bus is not None:
            om = float(om_bus)
        else:
            d_om = 0.0
            if self._th_prev is not None and dt > 0:
                d = (theta - self._th_prev) % 720.0
                if d > 360.0:
                    d -= 720.0
                d_om = d * D2R / dt
            self._th_prev = theta
            if dt > 0:
                self._om_lp += (d_om - self._om_lp) * min(1.0, dt / 0.02)
            om = self._om_lp
        cam_rps = abs(om) * 0.5 / (2.0 * math.pi)
        self.rpm_cam = cam_rps * 60.0
        cam_deg_s = max(abs(om) * 0.5 / D2R, 1e-9)
        self.cam_edge_us = (90.0 / cam_deg_s) * 1e6       # 4-window disk, INTERFACE task

        # actuators
        self._step_vanos(0, dt, float(u.get("vanos_in_duty", 0.5)), p_oil)
        self._step_vanos(1, dt, float(u.get("vanos_ex_duty", 0.5)), p_oil)
        self._step_ecc(dt, float(u.get("vvt_duty", 0.0)))

        vvt_ecc_deg = self.ecc_th / D2R
        vvt_lift_mm = interp(vvt_ecc_deg, self.ecc_pts)   # cycle max intake lift
        scale = vvt_lift_mm / IN_PEAK_MM                  # decoupler scaling of cam
        # Valvetronic collapses DURATION as well as peak lift
        dur_scale = 0.15 + 0.85 * (vvt_ecc_deg / 64.0)
        vin, vex = self.vanos_th[0] / D2R, self.vanos_th[1] / D2R

        th_cam_in = (0.5 * theta + vin) % 360.0
        th_cam_ex = (0.5 * theta + vex) % 360.0

        lift_in_mm, lift_ex_mm = [], []
        area_in, area_ex = [], []
        overlap = 0.0
        for i in range(4):
            phi = (theta + PHASE_CA[i]) % 720.0
            lin = self._cam_lift_mm(phi, self.in_center, self.in_half * dur_scale,
                                    self.cam_in_pts, vin) * scale
            lex = self._cam_lift_mm(phi, self.ex_center, self.ex_half,
                                    self.cam_ex_pts, vex)
            lift_in_mm.append(lin)
            lift_ex_mm.append(lex)
            a_in = self.n_valves * math.pi * self.d_in * self.sin45 * (lin * 1e-3)
            a_ex = self.n_valves * math.pi * self.d_ex * self.sin45 * (lex * 1e-3)
            # curtain-flow restriction: effective area collapses at low lift
            a_in *= min(1.0, 0.18 + 0.33 * lin)
            a_ex *= min(1.0, 0.18 + 0.33 * lex)
            area_in.append(max(a_in, self.area_floor))
            area_ex.append(max(a_ex, self.area_floor))
            overlap += (lin / IN_PEAK_MM) * (lex / EX_PEAK_MM)
        overlap *= 0.25

        dp = max(0.0, p_exh - p_man)
        target = self.egr_max * overlap * dp / (dp + self.egr_dp_ref)
        self.egr_frac += (target - self.egr_frac) * min(1.0, dt / self.egr_tau)
        self.egr_frac = max(0.0, min(self.egr_max, self.egr_frac))

        return {
            "lift_in": [l * 1e-3 for l in lift_in_mm],
            "lift_ex": [l * 1e-3 for l in lift_ex_mm],
            "lift_in_mm": lift_in_mm,
            "lift_ex_mm": lift_ex_mm,
            "area_in_cyl": area_in,
            "area_ex_cyl": area_ex,
            "vanos_in_actual_deg": vin,
            "vanos_ex_actual_deg": vex,
            "vvt_ecc_deg": vvt_ecc_deg,
            "vvt_lift_mm": vvt_lift_mm,
            "theta_cam_in_deg": th_cam_in,
            "theta_cam_ex_deg": th_cam_ex,
            "cam_in_edge_us": self.cam_edge_us,
            "cam_ex_edge_us": self.cam_edge_us,
            "internal_egr_frac": self.egr_frac,
            "rpm_cam": self.rpm_cam,
        }

    # ------------------------------------------------------------- snapshot
    def snapshot(self) -> dict:
        return {
            "vanos_in_th_rad": self.vanos_th[0], "vanos_in_om": self.vanos_om[0],
            "vanos_ex_th_rad": self.vanos_th[1], "vanos_ex_om": self.vanos_om[1],
            "vanos_in_spool": self.vanos_sp[0], "vanos_ex_spool": self.vanos_sp[1],
            "vvt_ecc_th_rad": self.ecc_th, "vvt_ecc_om": self.ecc_om,
            "internal_egr_frac": self.egr_frac, "rpm_cam": self.rpm_cam,
        }


# ---------------------------------------------------------------------------
# self-test: 2 s @ 750 rpm, dt = 5 ms, vvt_duty=+1, vanos_in_duty=1.0
#   expect: ecc in [60,64] deg and vvt_lift_mm >= 9.6 by t = 1.0 s
#           vanos_in_actual_deg >= +25 by t = 0.6 s
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dt, rpm, T = 0.005, 750.0, 2.0
    vt = Valvetrain()
    vt.reset()
    deg_per_step = rpm * 6.0 * dt                    # 750 rpm -> 4500 deg/s
    theta, t = 0.0, 0.0
    ecc_at_10 = lift_at_10 = vanos_at_06 = None
    o = {}
    checks = {"ecc_1s": False, "lift_1s": False, "vanos_06": False}
    for _ in range(int(round(T / dt))):
        o = vt.step(dt, {
            "theta_ca_deg": theta, "p_oil": 2.0e5,
            "vanos_in_duty": 1.0, "vanos_ex_duty": 0.5, "vvt_duty": 1.0,
            "p_manifold": 0.35e5, "p_exh_back": 1.05e5,
        })
        theta = (theta + deg_per_step) % 720.0
        t += dt
        if vanos_at_06 is None and t >= 0.6 - dt / 2:
            vanos_at_06 = o["vanos_in_actual_deg"]
            checks["vanos_06"] = vanos_at_06 >= 25.0
        if ecc_at_10 is None and t >= 1.0 - dt / 2:
            ecc_at_10, lift_at_10 = o["vvt_ecc_deg"], o["vvt_lift_mm"]
            checks["ecc_1s"] = 60.0 <= ecc_at_10 <= 64.0
            checks["lift_1s"] = lift_at_10 >= 9.6
        assert 0.0 <= o["theta_cam_in_deg"] < 360.0
        assert -24.0 - 1e-9 <= o["vanos_in_actual_deg"] <= 35.0 + 1e-9
        assert 0.0 <= o["vvt_ecc_deg"] <= 64.0 + 1e-9
        assert 0.0 <= o["internal_egr_frac"] <= 0.25 + 1e-9
        assert len(o["lift_in"]) == 4 and len(o["area_in_cyl"]) == 4
        assert all(o["area_in_cyl"][i] >= 0.5e-6 for i in range(4))

    ok = all(checks.values())
    print(f"t=1.0s: vvt_ecc={ecc_at_10:5.1f} deg  vvt_lift={lift_at_10:4.2f} mm   "
          f"t=0.6s: vanos_in={vanos_at_06:5.1f} deg")
    print(f"end:  vanos_ex={o['vanos_ex_actual_deg']:5.1f} deg  egr={o['internal_egr_frac']:.3f}  "
          f"cam_edge={o['cam_in_edge_us']:.0f} us (want ~40000 @750rpm)  "
          f"cam rpm={o['rpm_cam']:.0f}")
    print(f"areas: in={o['area_in_cyl'][0]*1e6:.1f}/{o['area_in_cyl'][1]*1e6:.1f} mm2 "
          f"ex={o['area_ex_cyl'][0]*1e6:.1f}/{o['area_ex_cyl'][1]*1e6:.1f} mm2  "
          f"lift_in_mm now={['%.2f' % x for x in o['lift_in_mm']]}")
    print("PASS" if ok else f"FAIL {checks}")
    raise SystemExit(0 if ok else 1)
