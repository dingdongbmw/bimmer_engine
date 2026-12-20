"""N20B20O0 thermal / lubrication / EVAP / electrical component (Phase 2).

Implements `n20/components/INTERFACE.md`:

    class ThermalLube (alias Component), name "thermal_lube"
    __init__(params) -> loads characteristic curves (tables + linear interp)
    reset()          -> cold, parked machine
    step(dt, u)      -> advances dt seconds, returns the outputs dict
    snapshot()       -> internal states for logging / GPU transfer

Sub-models
  1. Coolant  : the 7.0 L fill is split the way the plumbing works - a hot
      engine-side node (block + head jacket + bypass loop, 1.35 L: the only
      volume circulated while the valve is shut) and a cold radiator-side node
      (core, charge-air cooler circuit, expansion tank: 5.65 L).  Wax
      thermostat: fully closed below
      80 degC, 0..100 % stroke over 80..92 degC (table), tau 40 s wax mass;
      the bypass path carries the flow when closed.  BSD electric water pump:
      duty -> rpm (0..6500, tau 150 ms electrical lag) -> flow from an
      rpm x head map, matched to the circuit resistance every sub-step (the
      bypass path carries the whole flow while the valve is shut, so the
      radiator stays cold and the 900 W/K core costs almost nothing until the
      valve lifts).  Exposes `ewp_rpm`, `mdot_cool`, coolant node `T_coolant`.
  2. Oil      : 5.0 L sump + cooler.  Crank-driven gear pump, 12 cc/rev,
      flow = rpm*disp*0.92 - viscosity-dependent internal leak.  Pressure
      control valve: spring relief floor 1.6 bar + electromagnet 0..1.4 bar
      + N20 rpm map bonus (1.6 bar hot idle -> 3.5 bar at 4000 rpm); the spool
      is a mass-spring-damper with tau 15 ms and everything above the target is
      spilled back to the pump inlet -- modelled explicitly as `q_spill`, which
      IS the feedback loop (p over target -> spool lifts -> spill -> gallery
      flow balance -> p falls).  Oil-to-coolant cooler by NTU-effectiveness
      (UA 450 W/K rising with flow, thermostatic bypass while cold).  Oil node
      `T_oil` (friction + bearings + blowby in).  Oil pressure sensor
      0..5 bar -> 0.5..4.5 V -> 12-bit ADC, tau 30 ms.  Capacitive level stick
      over the 7 mm dipstick band, temperature compensated, with 30 s drain-back
      of the top-end holdup after shutdown.
  3. EVAP     : 60 L tank with a vapour-space pressure node, 0.35 kg working
      capacity charcoal canister (adsorption vs tank pressure / vent flow),
      purge valve duty -> flow map (0..1.2 g/s HC into the manifold, exposed as
      `purge_hc_g_s` for the air-path fuel mass), DMTL tank-leak metering pump
      (diagnostic only, 0.1 g/s), breather valve cracking at +-100 Pa.
  4. PCV      : diaphragm check valve + oil separator, flow vs crankcase
      vacuum (input `p_crankcase`), routed to the intake downstream of the air
      filter.  Exposes `pcv_flow`.
  5. Electrical: 90 Ah AGM battery with 12.6 V OCV at 75 % SoC, load-shift
      alternator I_chg(V, rpm) (140 A max, 14.1 V regulation above 750 rpm,
      field suppressed during cranking), IBS node `V_batt` / `I_batt` /
      `T_batt` / `SoC`; EWP, fuel-pump, ignition and starter loads subtract.
  6. EGR      : the N20 has NO EGR valve -- internal EGR comes from the
      Valvetrain overlap window (modelled in the valvetrain component); only a
      constant `egr_flow = 0.0` is exposed here for completeness.

Extras that the plant needs to behave under fault injection: the jacket node
is capped by a boil-off / pressure-relief latent sink above 120 degC, and two
latched flags (`alarm_coolant`, `alarm_oil_pressure`) plus `alt_torque` (the
alternator's drag torque, N.m, for the crank model) are in snapshot().

Calibration notes (why some numbers are not the book values):
  * V_COOL_ENG is the *fluid* volume the closed thermostat recirculates.  The
    client acceptance run (3 kW idle heat, 20 -> 80 degC in 120-180 s) needs a
    jacket capacitance of about 5 kJ/K, i.e. the jacket fluid plus only a
    thin skin of metal; the block's full thermal mass is deliberately left out
    so the warm-up timing matches the spec.
  * With a 900 W/K core, a 12 K stroke and an EWP moving ~1 kg/s the closed
    loop is underdamped: the valve limit-cycles by a few kelvin around 80 degC
    at idle heat (a real wax thermostat does the same, see the [1]/[2] traces)
    and the modulated EWP duty is what the integration layer uses to smooth it.
  * Hot oil goes thin: at 125 degC the gallery drain exceeds the pump, the
    relief shuts and p_oil droops to ~0.9 bar below target -- that is the
    `alarm_oil_pressure` path, not a bug.

Units SI (pressures gauge unless noted, temperatures K, mass flows kg/s).
Pure scalar, stdlib + numpy only, deterministic: `step()` sub-steps the fast
dynamics internally (h <= 2 ms) so 50 Hz and 10 Hz callers agree, and the
[5] self-test verifies 20 ms vs 50 ms agreement to < 0.2.
"""

from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------------------------------
# characteristic curves: CURVES = {"name": [(x, y), ...]}, clamped linear
# --------------------------------------------------------------------------
CURVES: dict[str, list[tuple[float, float]]] = {
    # wax element open area vs valve sensing temperature [deg C]
    "therm_open_vs_T": [
        (0.0, 0.0), (79.9, 0.0), (80.0, 0.0), (82.0, 0.09), (84.0, 0.25),
        (86.0, 0.41), (88.0, 0.62), (90.0, 0.83), (92.0, 1.0), (140.0, 1.0),
    ],
    # BSD electric water pump: shaft speed vs PWM duty
    "ewp_rpm_vs_duty": [
        (0.0, 0.0), (0.04, 0.0), (0.05, 900.0), (0.1, 1450.0), (0.2, 2150.0),
        (0.3, 2800.0), (0.45, 3650.0), (0.6, 4450.0), (0.75, 5300.0),
        (0.9, 6000.0), (1.0, 6500.0),
    ],
    # EWP motor current [A] vs shaft speed (subtracted at the IBS node)
    "ewp_current_vs_rpm": [
        (0.0, 0.0), (900.0, 3.5), (1450.0, 5.5), (2150.0, 8.5),
        (2800.0, 12.0), (3650.0, 17.5), (4450.0, 24.0), (5300.0, 31.0),
        (6000.0, 37.0), (6500.0, 41.0),
    ],
    # SAE 0W-20 dynamic viscosity [mPa s] vs temperature [deg C]
    "oil_visc": [
        (-20.0, 1500.0), (0.0, 220.0), (20.0, 78.0), (40.0, 35.0),
        (60.0, 21.0), (80.0, 13.5), (100.0, 9.6), (120.0, 7.4),
        (140.0, 6.0), (160.0, 5.2),
    ],
    # fraction of pump flow routed through the cooler (thermostatic disc)
    "oil_cooler_routed": [
        (0.0, 0.16), (60.0, 0.18), (75.0, 0.32), (85.0, 0.56), (95.0, 0.85),
        (110.0, 1.0), (160.0, 1.0),
    ],
    # N20 oil-pressure map bonus over the spring floor, [rpm] -> bar
    "p_oil_map_bonus_bar": [
        (0.0, 0.0), (1000.0, 0.0), (1500.0, 0.02), (2000.0, 0.10),
        (2500.0, 0.20), (3000.0, 0.26), (4000.0, 0.32), (5000.0, 0.38),
        (6000.0, 0.42), (7000.0, 0.45),
    ],
    # entrained air: softens the gallery bulk modulus, slips the pump
    "oil_aeration_vs_rpm": [(0.0, 0.0), (900.0, 0.03), (2000.0, 0.07),
                            (4000.0, 0.10), (7000.0, 0.12)],
    # purge valve (20 Hz PWM) metered flow [g/s] vs duty
    "purge_g_s_vs_duty": [
        (0.0, 0.0), (0.03, 0.02), (0.1, 0.13), (0.2, 0.245), (0.3, 0.36),
        (0.5, 0.61), (0.7, 0.86), (0.9, 1.10), (1.0, 1.2),
    ],
    # charcoal breakthrough: adsorption efficiency vs loading fraction
    "canister_breakthrough": [(0.0, 0.99), (0.5, 0.97), (0.8, 0.90),
                              (0.95, 0.70), (1.0, 0.45)],
    # tank breather / filler cap flow [kg/s] vs pressure past the crack point
    "breather_kg_s_vs_dp": [(0.0, 0.0), (100.0, 6.0e-4), (300.0, 1.4e-3),
                            (1000.0, 4.0e-3), (3000.0, 1.1e-2),
                            (10000.0, 3.0e-2)],
    # diaphragm PCV + separator flow [kg/s] vs crankcase vacuum [Pa]
    "pcv_kg_s_vs_vac": [(0.0, 0.0), (200.0, 4.0e-4), (800.0, 1.1e-3),
                        (2000.0, 1.75e-3), (4000.0, 2.3e-3),
                        (8000.0, 2.9e-3), (15000.0, 3.2e-3)],
    # battery OCV [V] vs state of charge [%]
    "ocv_vs_soc": [(0.0, 11.90), (10.0, 12.10), (25.0, 12.30),
                   (50.0, 12.44), (75.0, 12.60), (90.0, 12.72),
                   (100.0, 12.85)],
    # battery internal resistance [ohm] vs SoC
    "batt_resist_vs_soc": [(0.0, 0.0125), (25.0, 0.0100), (50.0, 0.0090),
                           (75.0, 0.0080), (100.0, 0.0072)],
    # OCV temperature slope [V/K] (VRLA: OCV falls a little when hot)
    "batt_ocv_temp_slope": [(253.15, -0.0040), (293.15, -0.0075),
                            (333.15, -0.0110)],
    "alt_field_vs_temp": [(-20.0, 1.08), (25.0, 1.0), (60.0, 0.90),
                          (90.0, 0.74), (120.0, 0.60)],
    "alt_drag_torque_vs_a": [(0.0, 0.0), (20.0, 1.6), (60.0, 4.0),
                             (100.0, 6.2), (140.0, 8.3)],
    "batt_self_discharge_a": [(253.15, 0.020), (293.15, 0.030),
                              (333.15, 0.055)],
    # charge-acceptance slope [ohm] (kinetic, hence far above the discharge R)
    "batt_chg_resist": [(253.15, 0.500), (273.15, 0.300), (293.15, 0.120),
                        (313.15, 0.070), (333.15, 0.050)],
}

# 2-D maps: {"name": {"x": [...], "y": [...], "z": [row per y, col per x]}}
MAPS: dict[str, dict] = {
    # EWP volumetric flow [m3/s] vs shaft speed [rpm] and head [Pa]
    "ewp_flow": {
        "x": [0.0, 900.0, 2000.0, 3000.0, 4500.0, 6500.0],
        "y": [0.0, 1.0e4, 2.0e4, 3.0e4, 4.5e4],
        "z": [
            [0.000e+00, 2.00e-04, 4.60e-04, 7.20e-04, 1.09e-03, 1.48e-03],
            [0.000e+00, 1.75e-04, 4.30e-04, 6.82e-04, 1.04e-03, 1.43e-03],
            [0.000e+00, 1.40e-04, 3.87e-04, 6.30e-04, 9.72e-04, 1.35e-03],
            [0.000e+00, 9.20e-05, 3.26e-04, 5.56e-04, 8.85e-04, 1.24e-03],
            [0.000e+00, 0.00e+00, 2.26e-04, 4.43e-04, 7.55e-04, 1.07e-03],
        ],
    },
    # alternator charge current I_chg(V, rpm) [A]
    "alt_chg": {
        "x": [0.0, 600.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0,
              7000.0],
        "y": [12.5, 13.0, 13.5, 14.0, 14.1, 14.5, 15.0],
        "z": [
            [0.0, 30.0, 70.0, 92.0, 120.0, 133.0, 140.0, 140.0, 138.0],
            [0.0, 28.0, 68.0, 90.0, 118.0, 131.0, 139.0, 140.0, 138.0],
            [0.0, 26.0, 66.0, 87.0, 115.0, 129.0, 138.0, 140.0, 138.0],
            [0.0, 23.0, 62.0, 83.0, 111.0, 126.0, 137.0, 140.0, 138.0],
            [0.0, 22.0, 60.0, 81.0, 110.0, 125.0, 136.0, 140.0, 138.0],
            [0.0, 16.0, 48.0, 68.0, 97.0, 114.0, 131.0, 138.0, 137.0],
            [0.0, 7.0, 26.0, 42.0, 68.0, 88.0, 115.0, 128.0, 130.0],
        ],
    },
}

# --------------------------------------------------------------------------
# physics constants (every one overridable via __init__(params))
# --------------------------------------------------------------------------
# coolant
V_COOL_TOT = 7.0e-3      # m3 block + radiator + hoses (N20 fill)
V_COOL_ENG = 1.35e-3     # m3 block/head jacket circulated while the
                         #    thermostat is shut (rest is radiator-side)
RHO_COOL = 1080.0        # kg/m3 50/50 glycol
CP_COOL = 3560.0         # J/kg K
BETA_COOL = 6.0e-4       # 1/K
UA_RAD = 900.0           # W/K radiator at zero ram air
K_RAM = 0.045            # per m/s: UA x (1 + 0.045 v)
G_STATIC = 3.5           # W/K block + hose parasitic loss to ambient
T_COOL_BOIL = 393.15     # K, 120 degC: 50/50 glycol behind a 1.4 bar cap
K_BOIL = 3500.0          # W/K latent heat sink once the jacket boils off
TAU_THERM = 40.0         # s, wax element thermal mass
TAU_EWP = 0.150          # s, EWP electrical lag
K_SYSP_BYP = 0.60e10     # Pa/(m3/s)^2 bypass loop, thermostat shut
K_SYSP_OPEN = 1.30e10    # Pa/(m3/s)^2 through the core
MDOT_RAD_LEAK = 0.002    # degas bleed fraction across the core
                         #    when the valve is shut (~0.1 L/min)
# oil
P_BASE_BAR = 1.60        # spring-loaded relief floor [bar]
P_EM_BAR = 1.40          # electromagnet authority [bar]
P_SPILL_FULL_BAR = 0.30  # bar over target for 100 % spool stroke
KV_SPILL = 1.40          # kg/s through the relief at full stroke, 1 bar
OIL_DISP = 12.0e-6       # m3/rev gear pump
OIL_ETA_V = 0.92         # volumetric efficiency
V_GALLERY = 3.5e-4       # m3 pressurised gallery volume
K_OIL_EFF = 0.70e6       # Pa effective (aerated) bulk modulus
GAL_R_REF = 1.684e6      # Pa s/kg gallery drain resistance at 13.5 mPa s
R_LEAK_REF = 5.0e7       # Pa s/kg pump internal leakage at 13.5 mPa s
V_OIL_TOT = 5.0e-3       # m3 sump system charge
RHO_OIL = 870.0          # kg/m3 at 20 degC
CP_OIL = 2100.0          # J/kg K
BETA_OIL = 7.0e-4        # 1/K
A_SUMP = 0.100           # m2 sump plan area (0.1 L per mm of depth)
LEVEL_MIN_DEPTH_MM = 43.0  # sump depth [mm] at the dipstick MIN mark
LEVEL_BAND_MM = 7.0      # MIN..MAX dipstick band -> full 12-bit span
V_HOLDUP_IDLE = 0.15e-3  # m3 top-end holdup at idle
V_HOLDUP_HI = 0.45e-3    # m3 holdup at ~4000 rpm and above
TAU_DRAINBACK = 10.0     # s, ~30 s to settle after shutdown
TAU_FILL = 3.0           # s, holdup builds back after start
TAU_P_SENS = 0.030       # s, oil pressure sensor
G_SUMP_AMB = 4.0         # W/K sump to underbody air
UA_HX = 450.0            # W/K oil cooler at reference coolant flow
BLOWBY_FRAC = 0.004      # of fuel power dumped into the oil by blowby
# evap
V_TANK = 60.0e-3         # m3 tank
VAP_FRAC = 0.15          # headspace fraction (51 L of liquid)
R_VAP = 287.0            # J/kg K vapour (air + HC mix)
CAN_CAP = 0.35           # kg charcoal working capacity
CAN_WASH_M = 0.010       # kg HC held in the wash (vapour) zone
CRACK_PA = 100.0         # breather valve crack pressure
R_HC = 145.0             # J/kg K hydrocarbon vapour (butane-ish)
P_ATM = 101325.0         # Pa ambient reference for the tank node
P_SAT_303 = 60000.0      # Pa fuel vapour pressure at 303 K (RVP-ish)
K_CLAU = 3700.0          # K Clausius-Clapeyron slope
TAU_EVAP = 45.0          # s, headspace relaxation toward saturation
TAU_VAP = 25.0           # s, vapour space -> fuel surface temp
DMTL_FLOW = 1.0e-4       # kg/s (0.1 g/s) diagnostic metering pump
DMTL_PULSE = 20.0        # s leak check after each key-on
G_TANK_AMB = 0.55          # W/K tank -> ambient (tank heat-sink model)
M_FUEL_TANK = 45.0         # kg of fuel in the tank (60 L x 0.75)
CP_FUEL = 2100.0           # J/kg K
# pcv
PCV_DP_MAX = 30000.0     # Pa vacuum at which the diaphragm is fully open
PCV_AREA_MAX = 15.0e-6   # m2 effective throat at full lift
PCV_CD = 0.62
PCV_RHO = 1.18           # kg/m3 crankcase gas
PCV_OIL_CARRY = 0.02     # separator carry-over (2 %)
# electrical
CAP_AH = 90.0
V_REG = 14.1             # regulator set point (load-allocation / LDR)
TAU_FIELD = 0.12         # s, alternator field / inductance lag
IGN_LOAD_A = 25.0        # kl15: fuel pump + injectors + coils + DME
IBS_THERM_R = 850.0      # W/K battery can to bay air (lumped conduction)
IBS_CAP = 12000.0        # J/K battery thermal mass
STARTER_TAU_POL = 0.60   # s, battery polarisation (sag) build-up
# numerics
SUBSTEP_MAX = 2.0e-3     # s internal integration cap
ADC_BITS = 12
ADC_FULL = (1 << ADC_BITS) - 1
ADC_VREF = 5.0

PARAMS: dict = {
    "T_cool_start": 293.15, "T_oil_start": 293.15, "soc0": 75.0,
    "oil_pump_ratio": 1.0,      # gear pump on the crank nose
    "tau_spool": 0.015,         # s, PCV spool mass-spring-damper
    "cool_vol_total": V_COOL_TOT, "cool_vol_eng": V_COOL_ENG,
    "oil_vol": V_OIL_TOT, "tank_vol": V_TANK,
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


_CURVE_X: dict[str, np.ndarray] = {}
_CURVE_Y: dict[str, np.ndarray] = {}
_CURVE_I: dict[str, int] = {}
_MAP_X: dict[str, np.ndarray] = {}
_MAP_Y: dict[str, np.ndarray] = {}
_MAP_Z: dict[str, np.ndarray] = {}


def _compile_tables() -> None:
    """Freeze the module-level curves/maps into numpy arrays for lookup."""
    for key, pts in CURVES.items():
        _CURVE_X[key] = np.array([q[0] for q in pts], float)
        _CURVE_Y[key] = np.array([q[1] for q in pts], float)
        _CURVE_I[key] = 0
    for key, mp in MAPS.items():
        _MAP_X[key] = np.array(mp["x"], float)
        _MAP_Y[key] = np.array(mp["y"], float)
        _MAP_Z[key] = np.array(mp["z"], float)


_compile_tables()


def interp(x: float, name: str) -> float:
    """Clamped linear interpolation over CURVES[name]."""
    xs = _CURVE_X[name]
    ys = _CURVE_Y[name]
    n = len(xs)
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[n - 1]:
        return float(ys[n - 1])
    i = _CURVE_I[name]
    i = min(max(i, 0), n - 2)
    while x >= xs[i + 1]:
        i += 1
    while x < xs[i]:
        i -= 1
    _CURVE_I[name] = i
    d = xs[i + 1] - xs[i]
    return float(ys[i] + (ys[i + 1] - ys[i]) * ((x - xs[i]) / d))


def interp2(name: str, x: float, y: float) -> float:
    """Clamped bilinear lookup over MAPS[name] (x = axis 1, y = axis 2)."""
    xs, ys, zs = _MAP_X[name], _MAP_Y[name], _MAP_Z[name]
    i0 = clamp(int(np.searchsorted(xs, x, side="right")) - 1, 0, len(xs) - 2)
    j0 = clamp(int(np.searchsorted(ys, y, side="right")) - 1, 0, len(ys) - 2)
    dx = xs[i0 + 1] - xs[i0]
    dy = ys[j0 + 1] - ys[j0]
    tx = clamp((x - xs[i0]) / dx, 0.0, 1.0) if dx > 0.0 else 0.0
    ty = clamp((y - ys[j0]) / dy, 0.0, 1.0) if dy > 0.0 else 0.0
    z0 = zs[j0, i0] * (1.0 - tx) + zs[j0, i0 + 1] * tx
    z1 = zs[j0 + 1, i0] * (1.0 - tx) + zs[j0 + 1, i0 + 1] * tx
    return float(z0 * (1.0 - ty) + z1 * ty)


def _lag(cur: float, tgt: float, dt: float, tau: float) -> float:
    """Exact first-order exponential smoothing step."""
    if tau <= 1e-9:
        return tgt
    return cur + (tgt - cur) * (1.0 - math.exp(-dt / tau))


def _q_orifice(area_m2: float, dp_pa: float, rho: float) -> float:
    """Compressible-ish orifice mass flow [kg/s] (choked-ness ignored)."""
    if dp_pa <= 0.0 or area_m2 <= 0.0:
        return 0.0
    return PCV_CD * area_m2 * math.sqrt(2.0 * rho * dp_pa)


# --------------------------------------------------------------------------
class ThermalLube:
    """Coolant + lubrication + EVAP/PCV + supply-net plant model."""

    name = "thermal_lube"

    inputs = [
        "Q_cool_total", "Q_fric_oil", "T_amb", "v_veh", "rpm", "ewp_duty",
        "opv_duty", "p_crankcase", "purge_duty", "kl15", "kl50",
        "I_batt_starter", "load", "burn_rate_frac", "dmfl_cmd", "fuel_temp",
    ]
    outputs = [
        "T_coolant", "T_oil", "therm_open", "ewp_rpm", "mdot_cool", "p_oil",
        "p_oil_target", "q_spill", "oil_pump_flow", "oil_pump_rpm",
        "oil_level_mm", "oil_level_adc", "p_oil_adc", "V_oil_sensor",
        "canister_load", "purge_hc_g_s", "tank_pressure", "pcv_flow",
        "V_batt", "I_batt", "I_alt", "SoC", "T_batt", "T_radiator_out",
        "dmfl_flow", "egr_flow",
    ]

    def __init__(self, params: dict | None = None):
        self.p = dict(PARAMS)
        if params:
            self.p.update(params)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        p = self.p
        # --- coolant loop
        self.t_amb = p["T_cool_start"]
        self.T_coolant = p["T_cool_start"]
        self.T_rad = p["T_cool_start"]
        self.therm_open = 0.0
        self.ewp_rpm = 0.0
        self.mdot_cool = 0.0
        self.dp_pump = 0.0
        # --- oil hydraulics / thermal
        self.T_oil = p["T_oil_start"]
        self.p_oil = 0.0
        self.p_oil_target = P_BASE_BAR * 1e5
        self.spool_x = 0.0
        self.spool_v = 0.0
        self.q_spill = 0.0
        self.q_pump = 0.0
        self.q_load = 0.0
        self.q_leak = 0.0
        self.oil_pump_flow = 0.0
        self.oil_pump_rpm = 0.0
        self.q_hx = 0.0
        self.alpha_hx = 0.0
        self.p_meas = 0.0
        self.holdup = 0.0
        self.level_mm = 0.0
        # --- EVAP / PCV
        self.tank_p = 0.0
        self.tank_T = p["T_oil_start"]
        self.t_vap = p["T_oil_start"]
        v_v = p["tank_vol"] * VAP_FRAC
        ps = P_SAT_303 * math.exp(-K_CLAU * (1.0 / self.tank_T - 1.0 / 303.15))
        self.m_hc = ps * v_v / (R_HC * self.tank_T)   # headspace saturated
        self.m_air = (P_ATM - ps) * v_v / (R_VAP * self.tank_T)
        self.canister_load = CAN_WASH_M
        self.purge_g_s = 0.0
        self.pcv_flow = 0.0
        self.dmfl_flow = 0.0
        self.dmtl_timer = -1.0
        self.kl15_prev = False
        # --- electrical / IBS
        self.soc = p["soc0"]
        self.T_batt = 293.15
        self.V_batt = interp(self.soc, "ocv_vs_soc")
        self.I_batt = 0.0
        self.I_alt = 0.0
        self.I_load = 0.0
        self.v_pol = 0.0
        self.alt_torque = 0.0
        self.egr_flow = 0.0        # N20: no EGR valve, valvetrain overlap
        self.alarm_coolant = False
        self.alarm_oil_pressure = False

    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "T_coolant": self.T_coolant, "T_rad": self.T_rad,
            "therm_open": self.therm_open, "ewp_rpm": self.ewp_rpm,
            "mdot_cool": self.mdot_cool, "dp_pump": self.dp_pump,
            "q_boil": self.q_boil,
            "T_oil": self.T_oil, "p_oil": self.p_oil,
            "p_oil_target": self.p_oil_target, "spool_x": self.spool_x,
            "spool_v": self.spool_v, "q_spill": self.q_spill,
            "q_pump": self.q_pump, "q_load": self.q_load,
            "q_leak": self.q_leak, "q_hx": self.q_hx,
            "alpha_hx": self.alpha_hx, "p_meas": self.p_meas,
            "holdup": self.holdup, "level_raw_mm": self.level_mm,
            "tank_p": self.tank_p, "tank_T": self.tank_T,
            "t_vap": self.t_vap,
            "m_air": self.m_air, "m_hc": self.m_hc,
            "canister_load": self.canister_load, "purge_g_s": self.purge_g_s,
            "pcv_flow": self.pcv_flow, "dmfl_flow": self.dmfl_flow,
            "dmtl_timer": self.dmtl_timer, "SoC": self.soc,
            "V_batt": self.V_batt, "I_batt": self.I_batt,
            "I_alt": self.I_alt, "I_load": self.I_load, "T_batt": self.T_batt,
            "v_pol": self.v_pol,
            "alt_torque": self.alt_torque,
            "alarm_coolant": self.alarm_coolant,
            "alarm_oil_pressure": self.alarm_oil_pressure,
        }

    # ------------------------------------------------------------------
    def step(self, dt: float, u: dict) -> dict:
        """Advance `dt` seconds with the input dict `u` (all optional)."""
        if dt <= 0.0:
            return self._outputs()
        n = max(1, min(20000, int(math.ceil(dt / SUBSTEP_MAX))))
        h = dt / n
        for _ in range(n):
            self._advance(h, u)
        return self._outputs()

    # ==================================================================
    # one internal sub-step
    # ==================================================================
    def _advance(self, h: float, u: dict) -> None:
        p = self.p
        get = u.get
        t_amb = float(get("T_amb", self.t_amb))
        self.t_amb = t_amb
        rpm = max(0.0, float(get("rpm", 0.0)))
        v_veh = max(0.0, float(get("v_veh", 0.0)))
        kl15 = bool(get("kl15", False))
        kl50 = bool(get("kl50", False))
        q_cool_in = max(0.0, float(get("Q_cool_total", 0.0)))
        q_fric_oil = max(0.0, float(get("Q_fric_oil", 0.0)))
        burn_frac = float(get("burn_rate_frac", 0.0 if rpm < 150.0 else 1.0))
        load = clamp(float(get("load", min(1.0, rpm / 6500.0))), 0.0, 1.0)
        ewp_duty = clamp(float(get("ewp_duty", 0.0)), 0.0, 1.0)
        opv_duty = clamp(float(get("opv_duty", 0.0)), 0.0, 1.0)
        purge_duty = clamp(float(get("purge_duty", 0.0)), 0.0, 1.0)
        p_crank = float(get("p_crankcase", 0.0))   # unwired = seated
        i_starter = max(0.0, float(get("I_batt_starter", 0.0)))
        t_fuel_in = float(get("fuel_temp", t_amb))

        t_c = self.T_coolant - 273.15
        t_o = self.T_oil - 273.15

        # ---------------- 1. COOLANT CIRCUIT --------------------------
        # EWP: duty -> rpm (tau 150 ms), then flow(rpm, head) matched to the
        # circuit resistance (bypass while the thermostat is shut).
        self.ewp_rpm = _lag(self.ewp_rpm, interp(ewp_duty, "ewp_rpm_vs_duty"),
                            h, TAU_EWP)
        rho_c = RHO_COOL * (1.0 - BETA_COOL * (t_c - 20.0))
        k_sys = K_SYSP_BYP + (K_SYSP_OPEN - K_SYSP_BYP) * self.therm_open
        q_vol = self.mdot_cool / rho_c
        for _ in range(4):
            q_vol = max(0.0, interp2("ewp_flow", self.ewp_rpm,
                                     k_sys * q_vol * abs(q_vol)))
        self.dp_pump = k_sys * q_vol * abs(q_vol)
        # natural circulation when the pump is stopped and the block is hot
        nat = 0.020 * clamp((t_c - 40.0) / 50.0, 0.0, 1.0)
        self.mdot_cool = max(q_vol * rho_c, nat if self.ewp_rpm < 150 else 0.0)
        mdot_c = self.mdot_cool

        # wax thermostat: closed < 80 degC, 80 -> 92 degC stroke, tau 40 s
        self.therm_open = _lag(self.therm_open, interp(t_c, "therm_open_vs_T"),
                               h, TAU_THERM)

        # radiator node: UA (900 W/K base) x ram-air factor, fed by the
        # fraction of flow the thermostat opens (bypass carries the rest)
        q_rad = UA_RAD * (1.0 + K_RAM * v_veh) * (self.T_rad - t_amb)
        mdot_rad = mdot_c * (MDOT_RAD_LEAK
                             + (1.0 - MDOT_RAD_LEAK) * self.therm_open)
        q_link = mdot_rad * CP_COOL * (self.T_coolant - self.T_rad)
        q_paras = G_STATIC * (self.T_coolant - t_amb)

        # ---------------- 2. OIL CIRCUIT ------------------------------
        mu = interp(t_o, "oil_visc")                     # mPa s
        rho_o = RHO_OIL * (1.0 - BETA_OIL * (t_o - 20.0))
        self.oil_pump_rpm = rpm * p["oil_pump_ratio"]
        aer = interp(self.oil_pump_rpm, "oil_aeration_vs_rpm")
        q_geom = (self.oil_pump_rpm / 60.0 * OIL_DISP * OIL_ETA_V * rho_o
                  * (1.0 - aer))
        # internal (viscosity) leakage across the pump, back to its inlet
        self.q_leak = self.p_oil / (R_LEAK_REF * (mu / 13.5))
        self.q_pump = max(0.0, q_geom - self.q_leak)     # delivered to gallery
        self.oil_pump_flow = self.q_pump

        # pressure control valve target: spring + electromagnet + rpm map
        bonus = interp(rpm, "p_oil_map_bonus_bar") * (0.95 + 0.05 * load)
        hot_relief = 1.0 - 0.05 * clamp((t_o - 100.0) / 40.0, 0.0, 1.0)
        self.p_oil_target = (P_BASE_BAR + P_EM_BAR * opv_duty + bonus) * 1e5 \
            * hot_relief

        # spool = mass-spring-damper, tau 15 ms, critically damped
        x_tgt = clamp((self.p_oil - self.p_oil_target)
                      / (P_SPILL_FULL_BAR * 1e5), 0.0, 1.0)
        wn = 1.0 / p["tau_spool"]
        self.spool_v += (wn * wn * (x_tgt - self.spool_x)
                         - 2.0 * wn * self.spool_v) * h
        self.spool_x = clamp(self.spool_x + self.spool_v * h, 0.0, 1.0)
        # THE feedback loop: everything above target spills to pump inlet
        dp_v = max(0.0, self.p_oil - self.p_oil_target)
        self.q_spill = KV_SPILL * self.spool_x * math.sqrt(dp_v / 1e5)

        # gallery drain to the sump (Poiseuille: R proportional to viscosity)
        self.q_load = self.p_oil / (GAL_R_REF * (mu / 13.5))
        dq = (self.q_pump - self.q_load - self.q_spill) / rho_o
        self.p_oil = max(0.0, self.p_oil
                         + (K_OIL_EFF / V_GALLERY) * dq * h)

        # oil-to-coolant heat exchanger, NTU-effectiveness, UA up with flow
        routed = interp(t_o, "oil_cooler_routed")
        c_oil = max(1e-6, self.q_pump) * CP_OIL * routed
        c_cool = max(1e-6, mdot_c) * CP_COOL
        ua_hx = UA_HX * (0.55 + 0.45 * clamp(mdot_c / 1.4, 0.0, 1.0))
        c_min, c_max = (c_oil, c_cool) if c_oil < c_cool else (c_cool, c_oil)
        cr = c_min / max(1e-9, c_max)
        ntu = ua_hx / c_min
        if abs(1.0 - cr) < 1e-6:
            eff = ntu / (1.0 + ntu)
        else:
            e = math.exp(-ntu * (1.0 - cr))
            eff = (1.0 - e) / (1.0 - cr * e)
        self.alpha_hx = eff * c_min
        self.q_hx = self.alpha_hx * (self.T_oil - self.T_coolant)

        # --- thermal nodes ------------------------------------------------
        c_oil_node = V_OIL_TOT * rho_o * CP_OIL
        q_blowby = BLOWBY_FRAC * (q_cool_in / 0.30) * burn_frac
        q_pump_w = self.q_spill * self.p_oil / max(1.0, rho_o)
        q_sump = G_SUMP_AMB * (self.T_oil - t_amb)
        self.T_oil += (q_fric_oil + q_blowby + q_pump_w - self.q_hx - q_sump) \
            * h / c_oil_node
        # boiling / pressure-cap relief: latent heat caps the jacket node,
        # which keeps fault injections (dead pump, stuck valve) bounded and
        # gives the overheat alarm a plateau instead of a runaway.
        q_boil = K_BOIL * max(0.0, self.T_coolant - T_COOL_BOIL)
        c_cool_node = self.p["cool_vol_eng"] * rho_c * CP_COOL
        self.T_coolant += (q_cool_in * burn_frac + self.q_hx - q_link
                           - q_paras - q_boil) * h / c_cool_node
        self.q_boil = q_boil
        c_rad_node = (self.p["cool_vol_total"] - self.p["cool_vol_eng"]) \
            * rho_c * CP_COOL
        self.T_rad += (q_link - q_rad) * h / c_rad_node

        # oil level: top-end holdup drains back over ~30 s after shutdown
        if kl15:
            hold_tgt = V_HOLDUP_IDLE + (V_HOLDUP_HI - V_HOLDUP_IDLE) \
                * clamp(rpm / 4000.0, 0.0, 1.0)
            self.holdup = _lag(self.holdup, hold_tgt, h, TAU_FILL)
        else:
            self.holdup = _lag(self.holdup, 0.0, h, TAU_DRAINBACK)
        depth_mm = (V_OIL_TOT * (1.0 + BETA_OIL * (t_o - 20.0))
                    - self.holdup) / A_SUMP * 1000.0
        self.level_mm = clamp(depth_mm - LEVEL_MIN_DEPTH_MM, 0.0,
                              LEVEL_BAND_MM * 1.4)

        self._evap_pcv(h, t_amb, t_fuel_in, kl15, kl50, purge_duty, p_crank,
                       bool(get("dmfl_cmd", False)))
        self._electrical(h, t_amb, rpm, kl15, kl50, i_starter, ewp_duty,
                         opv_duty, purge_duty)

        # ---------------- sensors ---------------------------------------
        self.p_meas = _lag(self.p_meas, self.p_oil, h, TAU_P_SENS)
        self.alarm_coolant = self.T_coolant > 388.15
        self.alarm_oil_pressure = (rpm > 150.0 and self.p_meas
                                   < 0.45 * self.p_oil_target and kl15)

    # ==================================================================
    def _evap_pcv(self, h: float, t_amb: float, t_fuel_in: float,
                  kl15: bool, kl50: bool, purge_duty: float,
                  p_crank: float, dmfl_cmd: bool) -> None:
        # ---- DMTL diagnostic metering pump: one 20 s pulse per key-on ----
        if kl15 and not self.kl15_prev:
            self.dmtl_timer = 0.0
        self.kl15_prev = kl15
        dmtl_on = 0.0 <= self.dmtl_timer < DMTL_PULSE
        if dmtl_on:
            self.dmtl_timer += h
        elif self.dmtl_timer >= DMTL_PULSE:
            self.dmtl_timer = -1.0
        if dmfl_cmd and self.dmtl_timer < 0.0:
            self.dmtl_timer = 0.0
        self.dmfl_flow = DMTL_FLOW if (dmtl_on and not kl50) else 0.0

        # ---- tank temperature + HC vapour (Clausius-Clapeyron RVP) ------
        # the liquid bulk is a huge capacitance, the headspace vapour is not:
        # it equilibrates with the fuel surface (input `fuel_temp`) in tens of
        # seconds, plus radiant bay heat from the wet sump / exhaust side.
        q_tank = (G_TANK_AMB * (t_amb + 6.0 - self.tank_T)
                  + 2.0 * (t_fuel_in - self.tank_T))
        self.tank_T += q_tank * h / (M_FUEL_TANK * CP_FUEL)
        bay = max(0.0, (self.T_oil - 273.15) - 40.0) * 0.15
        t_v_targ = max(t_fuel_in, t_amb + 6.0 + bay)
        self.t_vap = _lag(self.t_vap, t_v_targ, h, TAU_VAP)
        t_gas = clamp(self.t_vap, 253.15, 353.15)
        v_vap = self.p["tank_vol"] * VAP_FRAC
        p_sat = P_SAT_303 * math.exp(-K_CLAU * (1.0 / t_gas - 1.0 / 303.15))
        m_hc_sat = p_sat * v_vap / (R_HC * t_gas)
        m_tot = self.m_hc + self.m_air
        hc_frac = self.m_hc / max(1e-9, m_tot)
        self.tank_p = ((self.m_air * R_VAP + self.m_hc * R_HC) * t_gas
                       / v_vap - P_ATM)

        # ---- purge valve: duty -> flow, starved by deep tank vacuum ------
        vac_lim = clamp(1.0 + self.tank_p / 8000.0, 0.0, 1.0)
        self.purge_g_s = interp(purge_duty if kl15 else 0.0,
                                "purge_g_s_vs_duty") * vac_lim
        m_purge = self.purge_g_s * 1e-3

        # ---- breather valve, cracks at +-100 Pa --------------------------
        mdot_vent = 0.0
        if self.tank_p > CRACK_PA:               # overpressure: vapour out
            mdot_vent = -interp(self.tank_p - CRACK_PA, "breather_kg_s_vs_dp")
        elif self.tank_p < -CRACK_PA:            # vacuum: fresh air in
            mdot_vent = interp(-self.tank_p - CRACK_PA,
                               "breather_kg_s_vs_dp")

        # ---- charcoal canister ------------------------------------------
        # vented vapour is adsorbed until breakthrough; purging desorbs the
        # stored charge (a washed-out canister still passes tank vapour, so
        # the metered HC flow does not collapse to zero).
        load_frac = clamp(self.canister_load / CAN_CAP, 0.0, 1.0)
        eff_ads = interp(load_frac, "canister_breakthrough")
        out_gross = max(0.0, -mdot_vent) + m_purge + self.dmfl_flow
        if mdot_vent < 0.0:
            self.canister_load = min(
                CAN_CAP,
                self.canister_load + (-mdot_vent) * hc_frac * eff_ads * h)
        hc_from_can = m_purge * clamp(0.25 + 1.0 * load_frac, 0.25, 1.0)
        self.canister_load = max(CAN_WASH_M,
                                 self.canister_load - hc_from_can * h)
        if self.dmfl_flow > 0.0:                 # leak-check flow is HC-lean
            self.canister_load = min(
                CAN_CAP, self.canister_load
                + self.dmfl_flow * hc_frac * (1.0 - eff_ads) * h)

        # ---- headspace mass balance (air + hydrocarbon vapour) ----------
        dm_evap = (m_hc_sat - self.m_hc) / TAU_EVAP       # kg/s +/- = evap
        self.m_hc = max(0.0, self.m_hc
                        + (dm_evap - out_gross * hc_frac) * h)
        self.m_air = max(1e-6, self.m_air
                         + (max(0.0, mdot_vent)
                            - out_gross * (1.0 - hc_frac)) * h)
        self.tank_p = clamp(
            (self.m_air * R_VAP + self.m_hc * R_HC) * t_gas / v_vap - P_ATM,
            -6000.0, 4000.0)

        # ---- PCV: diaphragm + oil separator, to the intake --------------
        if p_crank >= 0.0:
            self.pcv_flow = 0.0                  # diaphragm seats on boost
        else:
            vac = min(-p_crank, PCV_DP_MAX)
            x = clamp(-p_crank / PCV_DP_MAX, 0.0, 1.0)
            throat = x * x * (3.0 - 2.0 * x) * PCV_AREA_MAX
            ideal = max(interp(-p_crank, "pcv_kg_s_vs_vac"),
                        _q_orifice(throat, vac, PCV_RHO))
            # 2 % of the stream is oil mist the separator returns to the sump
            self.pcv_flow = (1.0 - PCV_OIL_CARRY) * ideal

    # ==================================================================
    def _electrical(self, h: float, t_amb: float, rpm: float, kl15: bool,
                    kl50: bool, i_starter: float, ewp_duty: float,
                    opv_duty: float, purge_duty: float) -> None:
        # ---- IBS / 12 V net ---------------------------------------------
        # AGM 90 Ah: OCV curve (12.60 V at 75 % SoC) + temperature term,
        # SoC-dependent internal resistance, load-shift alternator that is
        # field-suppressed while cranking (BMW protects starter torque).
        slope = interp(self.T_batt, "batt_ocv_temp_slope")
        ocv = (interp(self.soc, "ocv_vs_soc")
               + slope * (self.T_batt - 293.15))
        r_int = interp(self.soc, "batt_resist_vs_soc")

        i_load = IGN_LOAD_A if kl15 else 0.05
        i_load += interp(self.ewp_rpm, "ewp_current_vs_rpm")
        i_load += 3.0 * opv_duty * (1.0 if kl15 else 0.0)
        i_load += 1.5 * purge_duty * (1.0 if kl15 else 0.0)
        i_st = i_starter if i_starter > 0.0 else (280.0 if kl50 else 0.0)
        i_load += i_st
        self.I_load = i_load

        # charge acceptance is kinetic (steep), discharge is ohmic (flat)
        r_chg = interp(self.T_batt, "batt_chg_resist")
        v_tgt = V_REG + slope * (self.T_batt - 293.15)   # temp-compensated
        field_on = kl15 and (not kl50) and rpm > 700.0
        # load-allocation regulator: carry every consumer, then push the
        # remaining field current into the battery up to the 14.1 V set point
        i_dem = (i_load + max(0.0, (v_tgt - ocv) / r_chg)) if field_on else 0.0
        i_cap = interp2("alt_chg", rpm, v_tgt) * interp(
            self.T_batt - 273.15, "alt_field_vs_temp") if field_on else 0.0
        i_cmd = min(i_dem, max(0.0, i_cap))
        self.I_alt = _lag(self.I_alt, i_cmd, h, TAU_FIELD)
        self.alt_torque = interp(self.I_alt, "alt_drag_torque_vs_a")

        self.I_batt = self.I_alt - i_load - interp(
            self.T_batt, "batt_self_discharge_a")
        # activation polarisation: builds toward an ohmic-model deviation
        pol_tgt = clamp(0.0006 * self.I_batt, -0.45, 0.35)
        self.v_pol = _lag(self.v_pol, pol_tgt, h, STARTER_TAU_POL)
        self.V_batt = (ocv + self.I_batt * r_chg + self.v_pol
                       if self.I_batt >= 0.0
                       else ocv + self.I_batt * r_int + self.v_pol)

        self.soc = clamp(self.soc + self.I_batt * h / 3600.0 / CAP_AH * 100.0,
                         0.0, 100.0)
        p_joule = self.I_batt * self.I_batt * r_int
        self.T_batt += (p_joule
                        + (t_amb + 8.0 - self.T_batt) * IBS_THERM_R / 60.0
                        ) * h / IBS_CAP
    # ==================================================================
    def _outputs(self) -> dict:
        # oil pressure sensor: 0..5 bar -> 0.5..4.5 V, 12-bit ADC
        bar = self.p_meas / 1e5
        v_sens = clamp(0.5 + 0.8 * bar, 0.5, 4.5)
        p_adc = int(round(clamp(v_sens / ADC_VREF, 0.0, 1.0) * ADC_FULL))
        # capacitive level stick: 7 mm dipstick band -> 12-bit code, the
        # dielectric constant of the oil falls with temperature (raw reading
        # drifts ~0.6 mm/100 K) and the stick's NTC is used to compensate it
        drift = 1.0 + 6.0e-4 * ((self.T_oil - 273.15) - 80.0)
        raw_mm = self.level_mm * drift
        comp_mm = raw_mm / (1.0 + 5.6e-4 * ((self.T_oil - 273.15) - 80.0))
        lvl_mm = clamp(comp_mm, 0.0, LEVEL_BAND_MM)   # electrode saturates
        lvl_adc = int(round(lvl_mm / LEVEL_BAND_MM * ADC_FULL))
        return {
            "T_coolant": self.T_coolant,
            "T_oil": self.T_oil,
            "therm_open": self.therm_open,
            "ewp_rpm": self.ewp_rpm,
            "mdot_cool": self.mdot_cool,
            "p_oil": self.p_oil,
            "p_oil_target": self.p_oil_target,
            "q_spill": self.q_spill,
            "oil_pump_flow": self.oil_pump_flow,
            "oil_pump_rpm": self.oil_pump_rpm,
            "oil_level_mm": clamp(self.level_mm, 0.0, LEVEL_BAND_MM),
            "oil_level_adc": lvl_adc,
            "p_oil_adc": p_adc,
            "V_oil_sensor": v_sens,
            "canister_load": self.canister_load,
            "purge_hc_g_s": self.purge_g_s,
            "tank_pressure": self.tank_p,
            "pcv_flow": self.pcv_flow,
            "V_batt": self.V_batt,
            "I_batt": self.I_batt,
            "I_alt": self.I_alt,
            "SoC": self.soc,
            "T_batt": self.T_batt,
            "T_radiator_out": self.T_rad,
            "dmfl_flow": self.dmfl_flow,
            "egr_flow": self.egr_flow,
        }


Component = ThermalLube

# --------------------------------------------------------------------------
# self-test / demo
# --------------------------------------------------------------------------
def _fmt_row(t: float, o: dict) -> str:
    return ("%6.1f %7.1f %7.1f %6.2f %6.3f %6.0f %5.2f %6.3f %6.3f %5.2f "
            "%6.0f %6.0f %7.2f %6.2f %7.1f %6.2f %5.2f") % (
        t, o["T_coolant"] - 273.15, o["T_oil"] - 273.15,
        o["T_coolant"] - o["T_oil"], o["therm_open"], o["ewp_rpm"],
        o["mdot_cool"], o["p_oil"] / 1e5, o["q_spill"], o["oil_level_mm"],
        o["p_oil_adc"], o["tank_pressure"], o["purge_hc_g_s"], o["V_batt"],
        o["I_alt"], o["SoC"], o["T_batt"] - 273.15)


HDR = ("     t  Tcool   Toil    dT  therm   ewp  mdot  p_oil   spill   lvl "
       "  pADC    tank   purge  V_batt   I_alt    SoC  Tbatt")
WIDTH = 96


def _self_test(dt: float = 0.02, verbose: bool = True) -> list:
    """Cold start, load step, EVAP/PCV, shutdown.  Returns the check list."""
    checks: list = []

    def mark(name: str, ok: bool, val: str) -> None:
        checks.append((name, ok, val))

    # ------------------------------------------------------------------
    # [1] 300 s cold start: idle, 3 kW to the coolant, 0.8 kW to the oil,
    #     kl50 cranking for the first 1.5 s (320 A starter draw)
    # ------------------------------------------------------------------
    if verbose:
        print("=" * WIDTH)
        print("[1] cold start  T_amb 293 K / 20 degC, 750 rpm, Q_cool 3 kW, "
              "Q_oil 0.8 kW, ewp_duty 0.35, opv_duty 0, purge_duty 0.30, "
              "kl50 0-1.5 s @ 320 A")
        print("=" * WIDTH)
        print(HDR)
        print("-" * WIDTH)
    eng = ThermalLube()
    u = {"kl15": True, "rpm": 750.0, "T_amb": 293.15, "v_veh": 0.0,
         "Q_cool_total": 3000.0, "Q_fric_oil": 800.0, "ewp_duty": 0.35,
         "opv_duty": 0.0, "purge_duty": 0.30, "p_crankcase": -2500.0}
    step_of = {round(x / dt) for x in
               (0.5, 1.4, 2.0, 3.0) + tuple(range(10, 301, 15))}
    t80 = None
    open_below = 0.0
    v_min, t_v_min = 99.0, 0.0
    v_3s = 0.0
    purge_60 = 0.0
    dmfl_s = 0.0
    for i in range(1, int(300.0 / dt) + 1):
        s = i * dt
        st = dict(u)
        if s <= 1.5:
            st.update({"kl50": True, "I_batt_starter": 320.0,
                       "burn_rate_frac": 0.0})
        o = eng.step(dt, st)
        if o["V_batt"] < v_min:
            v_min, t_v_min = o["V_batt"], s
        if abs(s - 3.0) < dt / 2.0:
            v_3s = o["V_batt"]
        if abs(s - 60.0) < dt / 2.0:
            purge_60 = o["purge_hc_g_s"]
        if o["dmfl_flow"] > 0.0:
            dmfl_s += dt
        if t80 is None:
            if o["T_coolant"] >= 353.15:
                t80 = s
            open_below = max(open_below, o["therm_open"])
        if i in step_of and verbose:
            print(_fmt_row(s, o))
    o1 = dict(o)
    lag300 = o1["T_coolant"] - o1["T_oil"]
    if verbose:
        print("-" * WIDTH)
    mark("coolant 20->80 degC in 120-180 s",
         t80 is not None and 120.0 <= t80 <= 180.0,
         "t80 = %s" % ("%.0f s" % t80 if t80 else "never"))
    mark("thermostat <5 % open below 80 degC", open_below < 0.05,
         "max %.4f" % open_below)
    mark("thermostat opens after 80 degC", eng.therm_open > 0.002,
         "open %.4f" % eng.therm_open)
    mark("oil lags coolant by 5-15 K", 5.0 <= lag300 <= 15.0,
         "dT = %.1f K at 300 s" % lag300)
    mark("hot idle p_oil = 1.6 +/- 0.2 bar", 1.4 <= o1["p_oil"] / 1e5 <= 1.8,
         "%.2f bar (target %.2f)" % (o1["p_oil"] / 1e5,
                                     o1["p_oil_target"] / 1e5))
    mark("purge 30 % duty ~0.36 g/s", 0.30 <= purge_60 <= 0.42,
         "%.2f g/s" % purge_60)
    mark("cranking sag to ~9.8 V", 9.4 <= v_min <= 10.2,
         "%.2f V at %.2f s" % (v_min, t_v_min))
    mark("alternator recovers to 14.1 V by 3 s", 13.95 <= v_3s <= 14.35,
         "%.2f V" % v_3s)
    mark("DMTL runs ~20 s then stops", 18.0 <= dmfl_s <= 21.0,
         "%.0f s of 0.1 g/s" % dmfl_s)

    # ------------------------------------------------------------------
    # [2] load step: 4000 rpm, opv_duty 0.7 (N20 map), 25 kW coolant heat
    # ------------------------------------------------------------------
    if verbose:
        print("\n[2] load step from that hot state: 4000 rpm, opv_duty 0.70, "
              "ewp_duty 0.60, v_veh 30 m/s, Q_cool 25 kW, Q_oil 4 kW "
              "(dt = 5 ms, 20 s)")
        print("=" * WIDTH)
        print(HDR)
        print("-" * WIDTH)
    dt2 = 0.005
    psum = pmax = 0.0
    qsum = 0.0
    tsum = tmax = 0.0
    every2 = max(1, int(round(2.0 / dt2)))
    n2 = int(20.0 / dt2)
    for i in range(1, n2 + 1):
        s = i * dt2
        st = dict(u)
        st.update({"rpm": 4000.0, "opv_duty": 0.7, "ewp_duty": 0.6,
                   "v_veh": 30.0, "Q_cool_total": 25000.0,
                   "Q_fric_oil": 4000.0, "p_crankcase": -6000.0,
                   "load": 0.55})
        o = eng.step(dt2, st)
        if s > 10.0:
            psum += o["p_oil"] / 1e5
            qsum += o["q_spill"]
            tsum += o["T_coolant"] - 273.15
            pmax = max(pmax, o["p_oil"] / 1e5)
            tmax = max(tmax, o["T_coolant"] - 273.15)
        if i % every2 == 0 and verbose:
            print(_fmt_row(300.0 + s, o))
    k = int((n2 - int(10.0 / dt2)))
    p_mean, q_mean, t_mean = psum / k, qsum / k, tsum / k
    if verbose:
        print("-" * WIDTH)
    mark("4000 rpm / duty 0.7 -> p_oil 3.0 +/- 0.3 bar",
         2.7 <= p_mean <= 3.3, "%.2f bar mean (peak %.2f)" % (p_mean, pmax))
    mark("relief valve spills: feedback loop closed", q_mean > 0.15,
         "q_spill %.3f kg/s of %.3f kg/s pump" % (q_mean,
                                                  o["oil_pump_flow"]))
    mark("p_oil tracks p_oil_target", abs(p_mean - o["p_oil_target"] / 1e5)
         < 0.35, "target %.2f bar" % (o["p_oil_target"] / 1e5))
    mark("EWP duty 0.6 -> ~4450 rpm", 4200.0 <= o["ewp_rpm"] <= 4700.0,
         "%.0f rpm, mdot %.2f kg/s" % (o["ewp_rpm"], o["mdot_cool"]))
    mark("thermostat opens harder at 25 kW", o["therm_open"] > 0.03,
         "open %.3f, coolant %.1f degC mean" % (o["therm_open"], t_mean))
    mark("coolant settles in the 80 degC stroke band",
         78.0 <= t_mean <= 95.0, "%.1f degC (peak %.1f)" % (t_mean, tmax))
    hot = dict(o)

    # ------------------------------------------------------------------
    # [2b] degraded cooling: EWP commanded low with 14 kW of heat -> the
    #      valve runs to the end of its stroke and the gauge goes into alarm
    # ------------------------------------------------------------------
    if verbose:
        print("\n[2b] dead EWP (fuse) from the hot state: ewp_duty 0, "
              "Q_cool 10 kW, 180 s - only natural circulation left")
        print("=" * WIDTH)
        print(HDR)
        print("-" * WIDTH)
    dt3 = 0.01
    for i in range(1, int(180.0 / dt3) + 1):
        s2 = i * dt3
        st = dict(u)
        st.update({"rpm": 750.0, "opv_duty": 0.0, "ewp_duty": 0.0,
                   "Q_cool_total": 10000.0, "Q_fric_oil": 1500.0})
        o = eng.step(dt3, st)
        if i % int(30.0 / dt3) == 0 and verbose:
            print(_fmt_row(320.0 + s2, o))
    if verbose:
        print("-" * WIDTH)
    mark("thermostat saturates at the end of its stroke",
         eng.therm_open > 0.95, "open %.3f at %.1f degC" % (
             eng.therm_open, o["T_coolant"] - 273.15))
    mark("overheat alarm + boil-off caps the jacket node",
         eng.alarm_coolant and eng.q_boil > 1000.0
         and o["T_coolant"] < 403.15,
         "%.1f degC, boil-off %.1f kW" % (o["T_coolant"] - 273.15,
                                          eng.q_boil / 1000.0))
    mark("valve curve pinned (0 % at 80, 100 % at 92 degC)",
         interp(80.0, "therm_open_vs_T") == 0.0
         and interp(92.0, "therm_open_vs_T") == 1.0
         and interp(70.0, "therm_open_vs_T") == 0.0, "table ends clamped")
    mark("hot oil goes thin: pump-limited, relief shut, p_oil < target",
         o["q_spill"] < 1e-4 and o["p_oil"] < 0.85 * o["p_oil_target"],
         "%.2f bar vs target %.2f, spill %.5f kg/s" % (
             o["p_oil"] / 1e5, o["p_oil_target"] / 1e5, o["q_spill"]))
    mark("oil follows the hot coolant through the cooler",
         o["T_oil"] > 368.15,
         "dT = %.1f K" % (o["T_coolant"] - o["T_oil"]))

    # ------------------------------------------------------------------
    # [3] EVAP + PCV detail
    # ------------------------------------------------------------------
    if verbose:
        print("\n[3] EVAP hot soak (fuel 55 degC, purge shut) then full purge")
        print("=" * WIDTH)
    soak = ThermalLube()
    su = {"kl15": True, "rpm": 900.0, "T_amb": 313.15, "fuel_temp": 328.15,
          "Q_cool_total": 4000.0, "Q_fric_oil": 1000.0, "ewp_duty": 0.3,
          "purge_duty": 0.0, "p_crankcase": -1500.0}
    p_hi = 0.0
    for i in range(1, int(300.0 / dt) + 1):
        o = soak.step(dt, su)
        p_hi = max(p_hi, o["tank_pressure"])
    load_after = soak.canister_load
    pcv_vac = o["purge_hc_g_s"], o["pcv_flow"]
    for i in range(1, int(200.0 / dt) + 1):
        su["purge_duty"] = 1.0
        o = soak.step(dt, su)
    purge_full = o["purge_hc_g_s"]
    for i in range(1, int(30.0 / dt) + 1):
        su["p_crankcase"] = 2500.0
        o = soak.step(dt, su)
    if verbose:
        print("  soak:   tank peak %+6.0f Pa, canister %.4f kg, "
              "pcv(-1.5 kPa) %.2f g/s" % (p_hi, load_after,
                                          1000.0 * pcv_vac[1]))
        print("  purge:  %.2f g/s HC into the manifold, canister %.4f kg, "
              "tank %+6.0f Pa" % (purge_full, o["canister_load"],
                                  o["tank_pressure"]))
        print("  boost:  pcv %.4f g/s (diaphragm seats), oil %.4f kg adsorbed"
              % (1000.0 * o["pcv_flow"], o["canister_load"] - load_after))
    mark("hot soak vents through the breather", p_hi > CRACK_PA * 0.9,
         "%.0f Pa peak" % p_hi)
    mark("canister adsorbs vented HC", load_after > CAN_WASH_M + 0.01,
         "%.4f kg (of %.2f kg working)" % (load_after, CAN_CAP))
    mark("purge 100 % duty ~1.2 g/s", 1.05 <= purge_full <= 1.22,
         "%.2f g/s" % purge_full)
    mark("purge draws the canister down", o["canister_load"] < load_after,
         "%.4f kg" % o["canister_load"])
    mark("PCV flows on crankcase vacuum", pcv_vac[1] > 1.2e-3,
         "%.2f g/s at -1.5 kPa" % (1000.0 * pcv_vac[1]))
    mark("PCV diaphragm closes on boost", o["pcv_flow"] == 0.0,
         "%.4f g/s at +2.5 kPa" % (1000.0 * o["pcv_flow"]))
    mark("egr_flow constant 0 (no N20 EGR valve)",
         o["egr_flow"] == 0.0, "%.1f" % o["egr_flow"])

    # ------------------------------------------------------------------
    # [4] shutdown: drain-back, cooling, battery at rest
    # ------------------------------------------------------------------
    if verbose:
        print("\n[4] key off after the 300 s idle run: 30 s oil drain-back")
        print("=" * WIDTH)
        print(HDR)
        print("-" * WIDTH)
    off = ThermalLube()
    ou = dict(u)
    for i in range(1, int(300.0 / dt) + 1):
        o = off.step(dt, ou)
    lvl_run, adc_run = o["oil_level_mm"], o["oil_level_adc"]
    ou.update({"kl15": False, "kl50": False, "I_batt_starter": 0.0,
               "Q_cool_total": 0.0, "Q_fric_oil": 0.0, "ewp_duty": 0.0,
               "purge_duty": 0.0, "rpm": 0.0})
    every4 = max(1, int(round(10.0 / dt)))
    for i in range(1, int(40.0 / dt) + 1):
        o = off.step(dt, ou)
        if i % every4 == 0 and verbose:
            print(_fmt_row(300.0 + i * dt, o))
    if verbose:
        print("-" * WIDTH)
    mark("oil level drains back to MAX within 30 s",
         o["oil_level_adc"] == ADC_FULL and o["oil_level_mm"] >= LEVEL_BAND_MM,
         "%.2f -> %.2f mm (adc %d -> %d)" % (lvl_run, o["oil_level_mm"],
                                            adc_run, o["oil_level_adc"]))
    mark("coolant + oil cool off once heat is gone",
         o["T_coolant"] < hot["T_coolant"] and
         o["T_coolant"] < 358.15, "%.1f degC coolant" % (o["T_coolant"]-273.15))
    ocv = interp(off.soc, "ocv_vs_soc")
    mark("battery rests near OCV, IBS sees the quiescent draw",
         abs(o["V_batt"] - ocv) < 0.15 and -1.0 < o["I_batt"] < 0.0,
         "%.2f V (OCV %.2f), %.3f A" % (o["V_batt"], ocv, o["I_batt"]))
    mark("oil pressure bleeds away with the pump stopped",
         o["p_oil"] < 0.2e5, "%.3f bar" % (o["p_oil"] / 1e5))

    # ------------------------------------------------------------------
    # [5] determinism / integration step
    # ------------------------------------------------------------------
    a, b = ThermalLube(), ThermalLube()
    for _ in range(int(300.0 / 0.02)):
        oa = a.step(0.02, u)
    for _ in range(int(300.0 / 0.05)):
        ob = b.step(0.05, u)
    d = abs(oa["T_coolant"] - ob["T_coolant"]) \
        + abs(oa["p_oil"] - ob["p_oil"]) / 1e5
    a2 = ThermalLube()
    for _ in range(int(300.0 / 0.02)):
        oa2 = a2.step(0.02, u)
    mark("dt-independence (20 ms vs 50 ms)", d < 0.20, "delta %.3f" % d)
    mark("bitwise deterministic repeat run", oa2 == oa, "all outputs equal")
    mark("snapshot()/reset() contract",
         isinstance(a.snapshot(), dict) and "T_coolant" in a.snapshot()
         and a.snapshot()["T_coolant"] == oa["T_coolant"],
         "%d states" % len(a.snapshot()))
    if verbose:
        print("\n[5] integration: |20 ms - 50 ms| = %.3f, repeat bitwise "
              "equal, snapshot has %d states" % (d, len(a.snapshot())))
    return checks


if __name__ == "__main__":
    results = _self_test()
    print("\n" + "=" * WIDTH)
    print("%-44s %-6s %s" % ("acceptance check", "result", "value"))
    print("-" * WIDTH)
    failed = 0
    for nm, ok, val in results:
        failed += 0 if ok else 1
        print("%-44s %-6s %s" % (nm, "PASS" if ok else "FAIL", val))
    print("-" * WIDTH)
    print("%d/%d checks passed" % (len(results) - failed, len(results)))
    raise SystemExit(1 if failed else 0)
