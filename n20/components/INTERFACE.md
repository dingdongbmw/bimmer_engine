# N20 Phase 2 Physics — Component Interface Contract (v1)

Every component module in `n20/components/` implements:

```python
class Component:
    name = "..."            # unique id
    inputs  = [...]         # signal names consumed by step()
    outputs = [...]         # signal names produced by step()
    def __init__(self, params: dict | None = None): ...   # loads characteristic curves (tables + interp)
    def reset(self): ...
    def step(self, dt: float, u: dict) -> dict: ...       # advance dt seconds, return outputs dict
    def snapshot(self) -> dict: ...                        # internal states for logging/GPU transfer
```

## Conventions
- **Units SI**: pressure Pa, temp K, mass flow kg/s, torque N·m, angle rad (crank angles may also be exposed in deg CA where noted), rpm = rev/min, power W.
- **Crank angle**: `theta_ca_deg` 0..720, 0 = cyl1 TDC firing. Firing order **1-3-4-2** → cyl power strokes start at 0, 180, 540, 360 deg.
- **N20B20O0 geometry**: bore 84.0 mm, stroke 90.1 mm, rod 143.4 mm, CR 10.0:1, disp 1997 cc, redline 7000 rpm, idle 750 rpm.
- Curves: `CURVES = {"name": [(x, y), ...]}` module-level, linear interpolation with clamped ends.
- No third-party deps beyond stdlib + `numpy` (installed in `.venv`). Must be pure-scalar-safe (no GPU requirement); integration layer may vectorize.

## Shared signal bus names (integration wires these; components may add private ones)
- Kinematics: `theta_ca_deg`, `omega_crank` (rad/s), `rpm`, `alpha_crank` (rad/s²)
- Cylinders (lists of 4): `p_cyl` (Pa abs), `T_cyl_gas` (K), `blowby_flow` (kg/s), `tau_gas` (N·m), `m_air_cyl` (kg), `mf_fuel_cyl` (kg), `burn_frac` (0..1), `T_exh_port` (K)
- Valvetrain: `lift_in` (m), `lift_ex` (m), `vanos_in_actual_deg`, `vanos_ex_actual_deg`, `vvt_ecc_deg`, `vvt_lift_mm`, `theta_cam_in_deg`, `theta_cam_ex_deg`
- Air path: `p_filt_in`, `m_dot_maf` (kg/s), `p_charge_pipe` (Pa, pre-throttle), `T_charge_pipe` (K), `p_manifold` (Pa, post-throttle), `T_manifold` (K), `throttle_area_m2`, `wg_duty` (0..1), `dv_open` (bool), `p_atm` (Pa), `T_amb` (K), `v_veh` (m/s), `turbo_speed` (rad/s), `pr_comp` (pressure ratio)
- Fuel/comb: `p_rail` (Pa), `rail_target` (Pa), `inj_pw` (s ×4), `spark_adv_deg` (×4), `lambda_mix`, `T_cat` (K), `dp_cat` (Pa), `lam_up_wbs` (λ), `V_down_nbo` (V), `T_exh_pre_cat`, `T_exh_post_cat`, `nox_mg_s`, `hc_mg_s`, `co_g_s`
- Thermal/lube: `T_coolant` (K), `T_oil` (K), `therm_open` (0..1), `ewp_rpm`, `p_oil` (Pa), `oil_pump_rpm`, `opv_duty`, `oil_level_mm`, `p_oil_target`, `T_radiator_out`
- Emissions/vent: `purge_duty`, `canister_load` (kg), `dmfl_flow` (kg/s), `pcv_flow` (kg/s), `tank_pressure` (Pa)
- Starter/electrical: `starter_torque` (N·m), `starter_on` (bool), `V_batt` (V), `I_batt` (A), `ignition_kl15` (bool), `kl50` (bool)
- Sensors (12-bit ADC counts + GPTA ticks): `adc0_raw`, `adc1_raw`, `adc2_raw`, `fadc_knock_raw`, `crank_tooth_us`, `knock_intensity` (×4)
