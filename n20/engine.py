"""N20B20O0 Phase 2 FULL PHYSICS engine (drop-in replacement for Phase 1 mock).

Wires the 5 component physics models from n20/components/:
  cranktrain.py   slider-crank, J, starter, 60-2 sensor, blow-by, friction
  valvetrain.py   dual VANOS + Valvetronic III + 4-valve/cyl flow areas
  airpath.py      filter/MAF/compressor/intercooler/charge pipe/throttle/
                  manifold/header gas exchange + EWG + DV
  combustion.py   HPFP rail, HDEV5, Wiebe p_cyl ODE, knock, cat, LSU4.9+NB O2
  thermal_lube.py coolant+thermostat+EWP, oil pump+feedback OPV+cooler+level,
                  EVAP canister/purge/PCV, battery/alternator/IBS

into one 2.5 kHz crank-angle-resolved simulation, and serves the EXACT
`N20WaveformSnapshot` contract (n20/waveform_contract.py)
over 4-byte-BE JSON-over-TCP so `dme_tc1797_emu.py --live-engine` and the whole
31-ECU vehicle emulator fleet consume it unchanged.

NOTE vs Phase 1: Phase 1's mock used vvt_lift 0.35 mm AT idle which is not
physically consistent with MAP 950 hPa (a 0.35 mm lift would collapse MAP to
~300 hPa). Physically correct Valvetronic idle lift is ~2.0-2.5 mm; this engine
reproduces every OBSERVABLE Phase 1 waveform (rpm, MAP, boost, rail, lambda,
tooth period, CAN) with the lift settled where physics demands it.

CLI:
  --self-test            OFF->start->IDLE->PART_LOAD->WOT->IDLE assertions
  --baseline-compare     Phase 1 vs Phase 2 waveform fit PNG + error table
  --serve --host --port  TCP RPC server (default 127.0.0.1:17901)
  --sweep N [--gpu]      ensemble calibration sweep (torch/CUDA if available,
                         multiprocessing CPU otherwise)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import socketserver
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "components"))
sys.path.insert(0, HERE)

from cranktrain import CrankTrain          # noqa: E402
from valvetrain import Valvetrain          # noqa: E402
from airpath import AirPath                # noqa: E402
from combustion import Combustion, interp as cb_interp  # noqa: E402
from thermal_lube import ThermalLube       # noqa: E402
import thermal_lube as _tl                  # noqa: E402

# Integration-layer plant tuning: N20 high-temp wax thermostat (opens ~92 degC)
# so warm idle holds ~90-94 degC instead of over-cooling. thermal_lube precomputes
# _CURVE_X/_CURVE_Y at import, so rebuild those after mutating CURVES.
_tl.CURVES["therm_open_vs_T"] = [
    (0.0, 0.0), (89.9, 0.0), (90.0, 0.0), (91.0, 0.15), (92.0, 0.35),
    (94.0, 0.62), (96.0, 0.85), (98.0, 1.0), (140.0, 1.0),
]
_tl._CURVE_X["therm_open_vs_T"] = [p[0] for p in _tl.CURVES["therm_open_vs_T"]]
_tl._CURVE_Y["therm_open_vs_T"] = [p[1] for p in _tl.CURVES["therm_open_vs_T"]]
_tl._CURVE_I["therm_open_vs_T"] = 0

from waveform_contract import (        # noqa: E402
    OperatingMode, N20EngineState, N20WaveformSnapshot, clamp,
)
from waveforms import (       # noqa: E402
    compute_sensor_waveforms, compute_actuator_waveforms, compute_can_bus_state,
)

SIM_DT = 0.002  # 2 ms physics step (500 Hz), 40x oversample of 50 Hz publish
GEAR_RATIOS = {0: 0.0, 1: 3.6, 2: 2.2, 3: 1.55, 4: 1.22, 5: 1.0, 6: 0.85,
               7: 0.72, 8: 0.65}
TYRE_M = 0.65  # rolling radius m, final drive 3.23


class EngineController:
    """DME stand-in until Phase 2B closed-loop TC1797 peripheral execution.

    Mode setpoints + PI idle governor (Valvetronic eccentric position) +
    boost PI on the electronic wastegate.
    """

    def __init__(self):
        self.mode = OperatingMode.OFF
        self.pedal_pct = 0.0
        self.gear = 0
        self.v_veh = 0.0
        self.T_amb = 295.15
        self.ecc_int = 14.0          # idle eccentric setpoint (deg)
        self.ecc_p = 0.0             # idle proportional term
        self.boost_int = 0.0
        self.stall_t = 0.0
        self.kl15 = False
        self.kl50 = False
        self.running = False

    def set_mode(self, mode: OperatingMode):
        self.mode = mode
        self.kl15 = mode != OperatingMode.OFF
        self.kl50 = mode == OperatingMode.CRANKING
        if mode in (OperatingMode.OFF, OperatingMode.KL15_ON):
            self.running = False
        if mode == OperatingMode.IDLE:
            self.running = True
            self.kl50 = True   # auto-crank: starter releases via re-crank logic >350

    def outputs(self, rpm, ecc_deg, vanos_in, vanos_ex, p_pipe, rail, t_cool):
        m = self.mode
        throttle = {OperatingMode.OFF: 0.0, OperatingMode.KL15_ON: 0.0,
                    OperatingMode.CRANKING: 0.0, OperatingMode.IDLE: 0.0,
                    OperatingMode.PART_LOAD: 45.0, OperatingMode.WOT: 90.0}[m]
        if m == OperatingMode.PART_LOAD:
            throttle = 20.0 + self.pedal_pct * 0.7
        # idle governor: eccentric position PI on rpm error (running only)
        target_rpm = 750.0
        if m == OperatingMode.IDLE and self.running and rpm > 400:
            err = target_rpm - rpm
            self.ecc_int = clamp(self.ecc_int + err * 0.0022, 0.0, 40.0)
            self.ecc_p = clamp(0.010 * err, -8.0, 8.0)
        elif m in (OperatingMode.PART_LOAD, OperatingMode.WOT):
            self.ecc_int = 18.0 if m == OperatingMode.PART_LOAD else 64.0
        ecc_target = (self.ecc_int + self.ecc_p) if m == OperatingMode.IDLE else \
            (12.0 if m == OperatingMode.PART_LOAD else
             (64.0 if m == OperatingMode.WOT else 0.0))
        ecc_target = clamp(ecc_target, 0.0, 64.0)
        vvt_duty = clamp(3.5 * (ecc_target - ecc_deg), -1.0, 1.0)
        # boost PI on EWG
        boost_t = {OperatingMode.IDLE: 1015.0, OperatingMode.CRANKING: 1013.0,
                   OperatingMode.OFF: 1013.0, OperatingMode.KL15_ON: 1013.0,
                   OperatingMode.PART_LOAD: 1500.0, OperatingMode.WOT: 2213.0}[m]
        if m in (OperatingMode.PART_LOAD, OperatingMode.WOT):
            berr = boost_t - p_pipe / 100.0
            self.boost_int = clamp(self.boost_int + berr * 0.0008, 0.2, 0.95)
        else:
            self.boost_int = 0.0
        wg_duty = self.boost_int
        vanos_in_t = 0.15 if m == OperatingMode.IDLE else 0.85
        vanos_ex_t = 0.5 if m == OperatingMode.IDLE else 0.18
        vd_in = clamp(0.4 * (vanos_in_t * 59.0 - 24.0 - vanos_in) / 10.0 + vanos_in_t, 0.0, 1.0)
        vd_ex = clamp(0.4 * (vanos_ex_t * 64.0 - 20.0 - vanos_ex) / 10.0 + vanos_ex_t, 0.0, 1.0)
        lam = 0.88 if m == OperatingMode.CRANKING else (0.85 if m == OperatingMode.WOT else 1.0)
        fuel_on = self.kl15 and (rpm > 30.0) and m not in (OperatingMode.OFF,
                                                            OperatingMode.KL15_ON)
        if rpm > 6800.0:          # DME rev limiter: fuel cut
            fuel_on = False
        tau_load = {OperatingMode.IDLE: 10.0, OperatingMode.PART_LOAD: 15.0 + 55.0 * (rpm / 3500.0) ** 2,
                    OperatingMode.WOT: 95.0 + 40.0 * (rpm / 4500.0) ** 2}.get(m, 0.0)
        if m == OperatingMode.IDLE:
            tau_load = 10.0          # converter + accessories drag at warm idle
        if rpm < 400.0:              # cranking: no reflected driveline load
            tau_load = 0.0
        return {
            "throttle_angle_deg": throttle, "vvt_duty": vvt_duty,
            "wg_duty": wg_duty, "vanos_in_duty": vd_in, "vanos_ex_duty": vd_ex,
            "lambda_target": lam, "fuel_on": fuel_on, "tau_load": tau_load,
            "ewp_duty": (clamp(0.06 + 0.45 * (t_cool - 365.0) / 10.0, 0.06, 0.75)
                         if self.kl15 else 0.0),
            "opv_duty": clamp(0.3 + rpm / 6000.0, 0.0, 1.0),
            "purge_duty": 0.3 if m == OperatingMode.IDLE else 0.05,
            "ecc_target": ecc_target, "boost_target_hpa": boost_t,
            "vanos_in_target_deg": vanos_in_t * 59.0 - 24.0,
            "vanos_ex_target_deg": vanos_ex_t * 64.0 - 20.0,
        }


class FirmwareActuatorController:
    """Actuator receiver for real TC1797 DME firmware closed-loop control.

    Holds the latest actuator packet pushed by the TC1797 bridge via
    `set_actuators`, applies physical safety clamps, and pairs them with
    vehicle/driver state (KL15/KL50, pedal, gear, driveline load) from
    `EngineController`.
    """

    TELEMETRY_KEYS = (
        "ecc_target",
        "boost_target_hpa",
        "vanos_in_target_deg",
        "vanos_ex_target_deg",
        "idle_rpm_target",
    )

    def __init__(self):
        self.actuators = {
            "throttle_angle_deg": 0.0,
            "vvt_duty": 0.0,
            "wg_duty": 0.0,
            "vanos_in_duty": 0.15,
            "vanos_ex_duty": 0.5,
            "lambda_target": 1.0,
            "fuel_on": False,
            "ewp_duty": 0.06,
            "opv_duty": 0.3,
            "purge_duty": 0.0,
            "rail_target_pa": None,
            "spark_adv_deg": None,
            "inj_pw_s": None,
            "mf_fuel_cmd_kg": None,
        }
        self.firmware_telemetry = {}
        self.last_firmware_update_s = 0.0
        self.firmware_updates_count = 0

    @staticmethod
    def _clamp_scalar_or_4(val, lo, hi):
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            if len(val) != 4:
                raise ValueError(f"Expected 4-element list, got {len(val)}")
            return [clamp(float(v), lo, hi) for v in val]
        return clamp(float(val), lo, hi)

    def update(self, actuators=None, telemetry=None):
        if actuators:
            a = self.actuators
            if "throttle_angle_deg" in actuators and actuators["throttle_angle_deg"] is not None:
                a["throttle_angle_deg"] = clamp(float(actuators["throttle_angle_deg"]), 0.0, 90.0)
            if "vvt_duty" in actuators and actuators["vvt_duty"] is not None:
                a["vvt_duty"] = clamp(float(actuators["vvt_duty"]), -1.0, 1.0)
            if "wg_duty" in actuators and actuators["wg_duty"] is not None:
                a["wg_duty"] = clamp(float(actuators["wg_duty"]), 0.0, 1.0)
            if "vanos_in_duty" in actuators and actuators["vanos_in_duty"] is not None:
                a["vanos_in_duty"] = clamp(float(actuators["vanos_in_duty"]), 0.0, 1.0)
            if "vanos_ex_duty" in actuators and actuators["vanos_ex_duty"] is not None:
                a["vanos_ex_duty"] = clamp(float(actuators["vanos_ex_duty"]), 0.0, 1.0)
            if "lambda_target" in actuators and actuators["lambda_target"] is not None:
                a["lambda_target"] = clamp(float(actuators["lambda_target"]), 0.7, 1.3)
            if "fuel_on" in actuators and actuators["fuel_on"] is not None:
                a["fuel_on"] = bool(actuators["fuel_on"])
            if "ewp_duty" in actuators and actuators["ewp_duty"] is not None:
                a["ewp_duty"] = clamp(float(actuators["ewp_duty"]), 0.0, 1.0)
            if "opv_duty" in actuators and actuators["opv_duty"] is not None:
                a["opv_duty"] = clamp(float(actuators["opv_duty"]), 0.0, 1.0)
            if "purge_duty" in actuators and actuators["purge_duty"] is not None:
                a["purge_duty"] = clamp(float(actuators["purge_duty"]), 0.0, 1.0)
            if "rail_target_pa" in actuators:
                v = actuators["rail_target_pa"]
                a["rail_target_pa"] = None if v is None else clamp(float(v), 3.0e6, 22.0e6)
            if "spark_adv_deg" in actuators:
                a["spark_adv_deg"] = self._clamp_scalar_or_4(actuators["spark_adv_deg"], -10.0, 50.0)
            if "inj_pw_s" in actuators:
                a["inj_pw_s"] = self._clamp_scalar_or_4(actuators["inj_pw_s"], 0.0, 0.025)
            if "mf_fuel_cmd_kg" in actuators:
                a["mf_fuel_cmd_kg"] = self._clamp_scalar_or_4(actuators["mf_fuel_cmd_kg"], 0.0, 2.0e-4)
            for k in self.TELEMETRY_KEYS:
                if k in actuators and actuators[k] is not None:
                    self.firmware_telemetry[k] = float(actuators[k])
        if telemetry:
            for k, v in telemetry.items():
                self.firmware_telemetry[k] = v
        self.last_firmware_update_s = time.monotonic()
        self.firmware_updates_count += 1

    def outputs(self, driver_ctl: EngineController, rpm: float) -> dict:
        m = driver_ctl.mode
        tau_load = {
            OperatingMode.IDLE: 10.0,
            OperatingMode.PART_LOAD: 15.0 + 55.0 * (rpm / 3500.0) ** 2,
            OperatingMode.WOT: 95.0 + 40.0 * (rpm / 4500.0) ** 2,
        }.get(m, 0.0)
        if m == OperatingMode.IDLE:
            tau_load = 10.0
        if rpm < 400.0:
            tau_load = 0.0
        a = self.actuators
        t = self.firmware_telemetry
        return {
            "throttle_angle_deg": a["throttle_angle_deg"],
            "vvt_duty": a["vvt_duty"],
            "wg_duty": a["wg_duty"],
            "vanos_in_duty": a["vanos_in_duty"],
            "vanos_ex_duty": a["vanos_ex_duty"],
            "lambda_target": a["lambda_target"],
            "fuel_on": a["fuel_on"] and driver_ctl.kl15 and (rpm > 30.0)
            and m not in (OperatingMode.OFF, OperatingMode.KL15_ON),
            "tau_load": tau_load,
            "ewp_duty": a["ewp_duty"] if driver_ctl.kl15 else 0.0,
            "opv_duty": a["opv_duty"],
            "purge_duty": a["purge_duty"],
            "rail_target_pa": a["rail_target_pa"],
            "spark_adv_deg": a["spark_adv_deg"],
            "inj_pw_s": a["inj_pw_s"],
            "mf_fuel_cmd_kg": a["mf_fuel_cmd_kg"],
            "ecc_target": float(t.get("ecc_target", 0.0)),
            "boost_target_hpa": float(t.get("boost_target_hpa", 1013.25)),
            "vanos_in_target_deg": float(t.get("vanos_in_target_deg", 0.0)),
            "vanos_ex_target_deg": float(t.get("vanos_ex_target_deg", 0.0)),
        }


class N20PhysicsEngine:
    def __init__(self, warm: bool = True, control_mode: str = "standin"):
        if control_mode not in ("standin", "firmware"):
            raise ValueError(f"Invalid control_mode: {control_mode!r}")
        self.ct = CrankTrain()
        self.vt = Valvetrain()
        self.ap = AirPath()
        self.cb = Combustion()
        self.tl = ThermalLube({"T_cool_start": 363.15 if warm else 293.15,
                               "T_oil_start": 368.15 if warm else 293.15})
        self.ctl = EngineController()
        self.fw_ctl = FirmwareActuatorController()
        self.control_mode = control_mode
        self.tick = 0
        self.t = 0.0
        self._lock = threading.RLock()
        self.last = {}
        self.odometer_km = 84210
        self.soak_s = 3600

    # ------------------------------------------------------------- commands
    def set_control_mode(self, control_mode: str):
        with self._lock:
            if control_mode not in ("standin", "firmware"):
                raise ValueError(f"Invalid control_mode: {control_mode!r}")
            self.control_mode = control_mode

    def set_actuators(self, actuators=None, telemetry=None) -> int:
        with self._lock:
            self.fw_ctl.update(actuators=actuators, telemetry=telemetry)
            return self.fw_ctl.firmware_updates_count

    def status(self) -> dict:
        with self._lock:
            return {
                "ok": True,
                "control_mode": self.control_mode,
                "mode": self.ctl.mode.value,
                "rpm": self.ct.rpm,
                "firmware_updates": self.fw_ctl.firmware_updates_count,
                "firmware_active": (
                    self.control_mode == "firmware"
                    and self.fw_ctl.firmware_updates_count > 0
                ),
                "firmware_telemetry": dict(self.fw_ctl.firmware_telemetry),
            }
    def set_mode(self, mode):
        with self._lock:
            m = OperatingMode(mode) if not isinstance(mode, OperatingMode) else mode
            self.ctl.set_mode(m)
            if m == OperatingMode.CRANKING:
                self.ctl.kl50 = True
                self.ctl.running = False

    def set_pedal(self, pct):
        with self._lock:
            self.ctl.pedal_pct = clamp(pct, 0.0, 100.0)
            if self.ctl.mode == OperatingMode.IDLE and pct > 5.0:
                self.ctl.set_mode(OperatingMode.PART_LOAD)
            elif pct <= 2.0 and self.ctl.mode in (OperatingMode.PART_LOAD,
                                                  OperatingMode.WOT):
                self.ctl.set_mode(OperatingMode.IDLE)

    def set_gear(self, gear):
        with self._lock:
            self.ctl.gear = int(clamp(gear, 0, 8))

    def start_engine(self):
        self.set_mode(OperatingMode.CRANKING)

    # ---------------------------------------------------------------- step
    def step(self, dt: float = SIM_DT):
        with self._lock:
            c = self.ctl
            rpm = self.ct.rpm
            theta = self.ct.theta
            v_last = self.last
            fw_active = (self.control_mode == "firmware"
                         and self.fw_ctl.firmware_updates_count > 0)
            if fw_active:
                sp = self.fw_ctl.outputs(c, rpm)
            else:
                sp = c.outputs(rpm, v_last.get("vvt_ecc_deg", 0.0),
                               v_last.get("vanos_in_actual_deg", 0.0),
                               v_last.get("vanos_ex_actual_deg", 0.0),
                               v_last.get("p_charge_pipe", 101325.0),
                               v_last.get("p_rail", 5e6),
                               v_last.get("T_coolant", 363.15))
            # --- cranktrain (master kinematics; sees previous-step pressures)
            ct = self.ct.step(dt, {
                "p_cyl": v_last.get("p_cyl", [101325.0] * 4),
                "burn_rate": v_last.get("burn_rate", [0.0] * 4),
                "T_coolant": v_last.get("T_coolant", 363.15),
                "T_oil": v_last.get("T_oil", 368.15),
                "T_manifold": v_last.get("T_manifold", 320.0),
                "kl15": c.kl15, "kl50": c.kl50,
                "tau_load": sp["tau_load"],
            })
            theta, rpm = ct["theta_ca_deg"], ct["rpm"]
            # --- auto cranking -> idle transition
            if c.mode == OperatingMode.CRANKING and rpm > 480.0:
                c.set_mode(OperatingMode.IDLE)
                c.kl50 = False
            # --- stall detection + automatic re-crank (starter re-engages <320)
            if c.mode not in (OperatingMode.OFF, OperatingMode.KL15_ON):
                if rpm > 350.0:
                    c.stall_t = 0.0
                    c.kl50 = False
                elif not fw_active and rpm < 50.0:
                    c.stall_t += dt
                    if c.stall_t > 0.4:
                        c.kl50 = True
            # --- valvetrain
            vt = self.vt.step(dt, {
                "theta_ca_deg": theta, "p_oil": v_last.get("p_oil", 1.6e5),
                "vanos_in_duty": sp["vanos_in_duty"], "vanos_ex_duty": sp["vanos_ex_duty"],
                "vvt_duty": sp["vvt_duty"], "p_manifold": v_last.get("p_manifold", 101325.0),
                "p_exh_back": v_last.get("p_exh_manifold", 104000.0),
                "omega_crank": ct["omega_crank"],
            })
            # --- air path
            ap = self.ap.step(dt, {
                "theta_ca_deg": theta, "rpm": rpm, "T_amb": c.T_amb,
                "v_veh": c.v_veh, "wg_duty": sp["wg_duty"],
                "throttle_angle_deg": sp["throttle_angle_deg"],
                "area_in_cyl": vt["area_in_cyl"], "area_ex_cyl": vt["area_ex_cyl"],
                "p_cyl": v_last.get("p_cyl", [101325.0] * 4),
                "T_exh_port": ct["T_exh_port"], "dp_cat": v_last.get("dp_cat", 2000.0),
            })
            # --- fueling gate
            m_air = ap["m_air_cyl"] if sp["fuel_on"] else [0.0] * 4
            # DME-style relative load: manifold density x speed (Phase 1 baseline
            # maps rail 5 MPa idle -> 20 MPa WOT through this)
            load = clamp((ap["p_manifold"] / 1e5) * (rpm / 6500.0) * 0.9, 0.0, 1.0)
            cb_u = {
                "theta_ca_deg": theta, "rpm": rpm, "m_air_cyl": m_air,
                "p_manifold": ap["p_manifold"], "T_manifold": ap["T_manifold"],
                "lambda_target": sp["lambda_target"], "load_norm": load,
                "mdot_exh": ap["mdot_exh"], "T_exh_port": ct["T_exh_port"],
            }
            if fw_active:
                if sp.get("rail_target_pa") is not None:
                    cb_u["rail_target_pa"] = sp["rail_target_pa"]
                if sp.get("spark_adv_deg") is not None:
                    cb_u["spark_adv_deg"] = sp["spark_adv_deg"]
                if sp["fuel_on"]:
                    if sp.get("inj_pw_s") is not None:
                        cb_u["inj_pw_s"] = sp["inj_pw_s"]
                    if sp.get("mf_fuel_cmd_kg") is not None:
                        cb_u["mf_fuel_cmd_kg"] = sp["mf_fuel_cmd_kg"]
            cb = self.cb.step(dt, cb_u)
            # --- thermal + lubrication + EVAP + electrical
            tl = self.tl.step(dt, {
                "Q_cool_total": cb["Q_cool_total"],
                "Q_fric_oil": abs(ct["tau_fric"]) * ct["omega_crank"],
                "T_amb": c.T_amb, "v_veh": c.v_veh, "rpm": rpm,
                "ewp_duty": sp["ewp_duty"], "opv_duty": sp["opv_duty"],
                "purge_duty": sp["purge_duty"], "kl15": c.kl15,
                "kl50": c.kl50, "I_batt_starter": ct["I_batt_starter"],
                "p_crankcase": ct["p_crankcase"], "load": load,
            })
            self.last = {**cb, **ap, **vt, **tl, "rpm": rpm, "theta": theta,
                         "crank_tooth_us": ct["crank_tooth_us"],
                         "tau_gas": ct["tau_gas"], "tau_fric": ct["tau_fric"],
                         "V_batt_sag": ct["V_batt_sag"], "p_crankcase": ct["p_crankcase"],
                         "blowby_flow": ct["blowby_flow"], "T_exh_port": ct["T_exh_port"],
                         "P_indicated": cb["P_indicated"], "load_norm": load,
                         "setpoints": sp}
            self.tick += 1
            self.t += dt
            # vehicle speed kinematics from gear + rpm
            ratio = GEAR_RATIOS.get(c.gear, 1.0) * 3.23
            if ratio > 0:
                v = 2 * math.pi * 0.65 * (rpm / 60.0) / ratio
                c.v_veh += (v - c.v_veh) * min(1.0, dt / 1.5)
            else:
                c.v_veh *= (1.0 - min(1.0, dt / 3.0))
            return self.build_state()

    # ------------------------------------------------------------ contract
    def build_state(self) -> N20EngineState:
        L = self.last
        c = self.ctl
        rpm = L.get("rpm", 0.0)
        p_pipe_hpa = L.get("p_charge_pipe", 101325.0) / 100.0
        p_man_hpa = L.get("p_manifold", 101325.0) / 100.0
        omega = rpm * 2.0 * math.pi / 60.0
        torque = clamp(L.get("P_indicated", 0.0) / max(omega, 1.0), 0.0, 400.0)
        maf_kgh = L.get("m_dot_maf", 0.0) * 3600.0
        mf_mg = [m * 1e6 for m in L.get("mf_fuel_cyl", [0.0] * 4)]
        fuel_kgh = sum(mf_mg) * 1e-6 * (rpm / 120.0) * 4 * 3600.0 if rpm > 1 else 0.0
        sp_last = L.get("setpoints", {})
        if sp_last.get("spark_adv_deg") is not None and "spark_adv_deg" in L:
            adv = L["spark_adv_deg"]
        else:
            adv = cb_interp([(750, 14.0), (2000, 22.0), (4000, 28.0), (6500, 30.0)],
                            max(rpm, 1.0)) + L.get("knock_retard_deg", 0.0)
        m_air = L.get("m_air_cyl", [0.0] * 4)
        cap = 6.0e-4
        rel_load = clamp(sum(m_air) / 4.0 / cap * 100.0, 0.0, 255.0)
        mode = c.mode
        idle_tgt = (float(self.fw_ctl.firmware_telemetry["idle_rpm_target"])
                    if self.control_mode == "firmware"
                    and "idle_rpm_target" in self.fw_ctl.firmware_telemetry
                    else 750.0)
        st = N20EngineState(
            mode=mode, rpm=rpm,
            target_rpm=idle_tgt if mode == OperatingMode.IDLE else
            (250.0 if mode == OperatingMode.CRANKING else
             (3000.0 if mode == OperatingMode.PART_LOAD else
              (6500.0 if mode == OperatingMode.WOT else 0.0))),
            crank_angle_deg=L.get("theta", 0.0) % 720.0,
            coolant_temp_c=L.get("T_coolant", 363.15) - 273.15,
            oil_temp_c=L.get("T_oil", 368.15) - 273.15,
            intake_air_temp_c=L.get("T_manifold", 305.0) - 273.15,
            ambient_temp_c=c.T_amb - 273.15,
            ambient_pressure_hpa=1013.25,
            boost_pressure_hpa=p_pipe_hpa,
            manifold_pressure_hpa=p_man_hpa,
            rail_pressure_mpa=L.get("p_rail", 5e6) / 1e6,
            rail_target_mpa=L.get("rail_target", 5e6) / 1e6,
            lp_fuel_pressure_kpa=500.0 if c.kl15 else 0.0,
            throttle_pct=L.get("setpoints", {}).get("throttle_angle_deg", 0.0) / 0.9,
            pedal_pct=c.pedal_pct,
            vvt_eccentric_deg=L.get("vvt_ecc_deg", 0.0),
            vvt_lift_mm=L.get("vvt_lift_mm", 0.35),
            vanos_intake_deg=L.get("vanos_in_actual_deg", 0.0),
            vanos_intake_target_deg=L.get("setpoints", {}).get("vanos_in_target_deg", 0.0),
            vanos_exhaust_deg=L.get("vanos_ex_actual_deg", 0.0),
            vanos_exhaust_target_deg=L.get("setpoints", {}).get("vanos_ex_target_deg", 0.0),
            lambda_actual=L.get("lam_up_wbs", 1.0),
            lambda_target=L.get("setpoints", {}).get("lambda_target", 1.0),
            stft_factor=clamp(2.0 - L.get("lam_up_wbs", 1.0), 0.75, 1.25),
            ignition_timing_deg=adv,
            coil_dwell_ms=3.5 if rpm > 1 else 0.0,
            fuel_mass_mg_stroke=mf_mg,
            fuel_flow_kgh=fuel_kgh,
            maf_kgh=maf_kgh,
            rel_load_pct=rel_load,
            sae_load_pct=clamp(rel_load * 0.52, 0.0, 100.0),
            battery_v=L.get("V_batt", 12.4),
            kl15=c.kl15, kl50=c.kl50 and mode == OperatingMode.CRANKING,
            vehicle_speed_kmh=c.v_veh * 3.6, gear=c.gear,
            clutch_torque_nm=torque,
            egs_torque_req_nm=torque * 0.98,
            trans_oil_temp_c=min(115.0, 75.0 + rpm / 120.0),
            knock_v=[clamp(L.get("knock_intensity", 120.0) / 4095.0 * 2.0, 0.0, 1.0)] * 4,
        )
        return st

    def snapshot(self) -> N20WaveformSnapshot:
        st = self.build_state()
        sens = compute_sensor_waveforms(st)
        act = compute_actuator_waveforms(st)
        can = compute_can_bus_state(st, self.tick // 25, self.odometer_km, self.soak_s)
        return N20WaveformSnapshot(state=st, sensors=sens, actuators=act,
                                   can_bus=can, tick=self.tick, timestamp_s=self.t)

    def run_to_steady(self, seconds: float, publish_every: int = 250):
        n = int(seconds / SIM_DT)
        for _ in range(n):
            self.step()
        return self.snapshot()


# ------------------------------------------------------------------ server
def _recv_exact(sock, n):
    b = b""
    while len(b) < n:
        chunk = sock.recv(n - len(b))
        if not chunk:
            raise ConnectionError
        b += chunk
    return b


def send_json_frame(sock, payload):
    data = json.dumps(payload).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_json_frame(sock):
    (ln,) = struct.unpack(">I", _recv_exact(sock, 4))
    return json.loads(_recv_exact(sock, ln))


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        eng = self.server.engine
        try:
            while True:
                try:
                    req = recv_json_frame(self.request)
                except (ConnectionError, OSError):
                    break
                cmd = req.get("cmd")
                if cmd == "snapshot":
                    resp = eng.snapshot().to_dict()
                    resp["control_mode"] = eng.control_mode
                    resp["firmware_updates"] = eng.fw_ctl.firmware_updates_count
                elif cmd == "set_mode":
                    eng.set_mode(req.get("mode", "IDLE"))
                    resp = {"ok": True, "mode": req.get("mode")}
                elif cmd == "set_pedal":
                    eng.set_pedal(float(req.get("pedal_pct", 0.0)))
                    resp = {"ok": True}
                elif cmd == "set_gear":
                    eng.set_gear(int(req.get("gear", 0)))
                    resp = {"ok": True}
                elif cmd == "start_engine":
                    eng.start_engine()
                    resp = {"ok": True}
                elif cmd == "set_actuators":
                    updates = eng.set_actuators(req.get("actuators"), req.get("telemetry"))
                    resp = {"ok": True, "control_mode": eng.control_mode, "updates": updates}
                elif cmd == "set_control_mode":
                    try:
                        eng.set_control_mode(req.get("control_mode", "standin"))
                        resp = {"ok": True, "control_mode": eng.control_mode}
                    except ValueError as exc:
                        resp = {"ok": False, "error": str(exc)}
                elif cmd == "status":
                    resp = eng.status()
                else:
                    resp = {"ok": False, "error": f"unknown cmd {cmd}"}
                send_json_frame(self.request, resp)
        except Exception:
            pass


class EngineServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host, port, engine):
        super().__init__((host, port), _Handler)
        self.engine = engine


def serve(engine, host="127.0.0.1", port=17901, prewarm=True):
    if prewarm and engine.ctl.mode == OperatingMode.IDLE:
        t0 = time.monotonic()
        # In firmware mode with no packets yet, step() uses stand-in fallback to
        # spin up to warm idle cleanly, then hands off as soon as set_actuators arrives.
        while time.monotonic() - t0 < 150.0:
            for _ in range(500):
                engine.step()
            if 700.0 < engine.ct.rpm < 860.0:
                break
        print(f"[PHASE2] prewarm done in {time.monotonic() - t0:.1f}s wall, "
              f"rpm={engine.ct.rpm:.0f} (control_mode={engine.control_mode})")
    srv = EngineServer(host, port, engine)
    print(f"[PHASE2] N20B20O0 full-physics engine listening on {host}:{port} "
          f"(dt={SIM_DT}s, control_mode={engine.control_mode}, warm-start)")
    threading.Thread(target=_pacer, args=(engine,), daemon=True).start()
    srv.serve_forever()


def _pacer(engine):
    t0 = time.monotonic()
    n = 0
    while True:
        engine.step()
        n += 1
        if n % 500 == 0:
            wall = time.monotonic() - t0
            rtf = (n * SIM_DT) / max(wall, 1e-6)
            print(f"[PHASE2] sim_t={engine.t:.1f}s rpm={engine.last.get('rpm',0):.0f} "
                  f"realtime_factor={rtf:.1f}x")


# --------------------------------------------------------------- self-test
def _fmt_row(st: N20EngineState, snap: N20WaveformSnapshot):
    s = snap.sensors
    return (f"{st.mode.value:<10} {st.rpm:6.1f} {st.boost_pressure_hpa:8.1f} "
            f"{st.manifold_pressure_hpa:8.1f} {st.rail_pressure_mpa:6.2f} "
            f"{st.vvt_lift_mm:5.2f} {st.lambda_actual:6.3f} "
            f"{s.crank_60_2_tooth_period_us:9.2f} "
            f"{snap.actuators.injector_pw_ms[0]:6.3f}   {len(snap.can_bus.frames)}")


def run_self_test() -> int:
    eng = N20PhysicsEngine(warm=True)
    checks = []
    print("MODE       RPM    BOOST      MAP   RAIL  VVT    LAM  TOOTH_us  INJ_ms  CAN")
    print("-" * 80)
    s = eng.run_to_steady(3.0)
    print(_fmt_row(s.state, s))
    checks.append(("OFF: rpm==0", s.state.rpm < 1.0))
    eng.set_mode("KL15_ON")
    s = eng.run_to_steady(3.0)
    print(_fmt_row(s.state, s))
    checks.append(("KL15_ON: rail primes >1 MPa", s.state.rail_pressure_mpa > 1.0))
    eng.start_engine()
    fire_rpm = 0.0
    for k in range(1500):
        eng.step()
        if max(eng.last.get("burn_rate", [0.0])) > 5000.0:
            fire_rpm = eng.ct.rpm
            break
    s = eng.snapshot()
    print(_fmt_row(s.state, s))
    checks.append(("CRANKING: fires at 120-500 rpm", 120 < fire_rpm < 500))
    s = eng.run_to_steady(80.0)
    print(_fmt_row(s.state, s))
    st = s.state
    checks.append(("auto IDLE mode", st.mode == OperatingMode.IDLE))
    checks.append(("IDLE rpm 700-870 (ISV band)", 700 <= st.rpm <= 870))
    checks.append(("IDLE MAP 800-1080 hPa", 800 <= st.manifold_pressure_hpa <= 1080))
    checks.append(("IDLE boost 950-1100", 950 <= st.boost_pressure_hpa <= 1100))
    checks.append(("IDLE rail 4.3-5.8 MPa", 4.3 <= st.rail_pressure_mpa <= 5.8))
    checks.append(("IDLE lambda 0.95-1.05", 0.95 <= st.lambda_actual <= 1.05))
    checks.append(("battery 13.2-14.6 V", 13.2 <= st.battery_v <= 14.6))
    checks.append(("tooth 1180-1520 us", 1180 <= s.sensors.crank_60_2_tooth_period_us <= 1520))
    eng.set_mode("PART_LOAD")
    s = eng.run_to_steady(25.0)
    print(_fmt_row(s.state, s))
    checks.append(("PART_LOAD rpm 2200-3600", 2200 <= s.state.rpm <= 3600))
    checks.append(("PART_LOAD boost 1250-1800", 1250 <= s.state.boost_pressure_hpa <= 1800))
    eng.set_mode("WOT")
    s = eng.run_to_steady(35.0)
    print(_fmt_row(s.state, s))
    checks.append(("WOT boost 1800-2600", 1800 <= s.state.boost_pressure_hpa <= 2600))
    checks.append(("WOT rpm >4000", s.state.rpm > 4000))
    eng.set_mode("IDLE")
    s = eng.run_to_steady(60.0)
    print(_fmt_row(s.state, s))
    checks.append(("back to IDLE 700-870", 700 <= s.state.rpm <= 870))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print("PHASE2 SELF-TEST:", "PASS" if not bad else f"FAIL {bad}")
    return 0 if not bad else 1


# ---------------------------------------------------------- baseline compare
def baseline_compare() -> int:
    from waveforms import N20MockEngine
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p1 = N20MockEngine()
    p2 = N20PhysicsEngine(warm=True)
    p1.set_mode("IDLE")
    for _ in range(200):
        p1.step(0.05)
    p2.start_engine()
    for _ in range(60000):                       # settle Phase 2 at idle
        p2.step()
        if p2.ctl.mode == OperatingMode.IDLE and 700 < p2.ct.rpm < 820:
            break
    t1, t2, seq = [], [], []
    tt = 0.0
    for m, secs in [("IDLE", 5.0), ("PART_LOAD", 15.0), ("WOT", 15.0),
                    ("IDLE", 40.0)]:
        p1.set_mode(m)
        p2.set_mode(m)
        n = int(secs / 0.05)
        for _ in range(n):
            s1 = p1.step(0.05)
            s2 = p2.run_to_steady(25 * SIM_DT)   # 0.05 s of physics per sample
            t1.append(s1)
            t2.append(s2)
            seq.append(tt)
            tt += 0.05
    chans = [("rpm", lambda s: s.state.rpm),
             ("boost hPa", lambda s: s.state.boost_pressure_hpa),
             ("MAP hPa", lambda s: s.state.manifold_pressure_hpa),
             ("rail MPa", lambda s: s.state.rail_pressure_mpa),
             ("lambda", lambda s: s.state.lambda_actual),
             ("MAF kg/h", lambda s: s.state.maf_kgh)]
    errs = {}
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    for ax, (name, f) in zip(axes.flat, chans):
        a = [f(s) for s in t1]
        b = [f(s) for s in t2]
        errs[name] = max(abs(x - y) for x, y in zip(a, b))
        ax.plot(seq, a, label="Phase 1 mock")
        ax.plot(seq, b, label="Phase 2 physics")
        ax.set_title(f"{name}  (max err {errs[name]:.3g})")
        ax.legend(fontsize=7)
    fig.suptitle("N20B20O0 Phase 1 vs Phase 2 waveform fit")
    fig.tight_layout()
    out = os.path.join(HERE, "waveform_fit_phase2.png")
    fig.savefig(out, dpi=110)
    print("saved", out)
    print(f"{'channel':<12} {'max abs err':>12}")
    for k, v in errs.items():
        print(f"{k:<12} {v:12.3f}")
    return 0


# -------------------------------------------------------------------- sweep
def sweep(n_instances: int, use_gpu: bool):
    """Ensemble calibration sweep. GPU (torch) when available, else CPU pool."""
    if use_gpu:
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[SWEEP] torch {torch.__version__} device={dev} (reduced "
                  f"mean-value ensemble: 1-DOF crank + brake-torque map)")
            rpm = torch.full((n_instances,), 750.0, device=dev)
            load = torch.rand(n_instances, device=dev)
            tq = -2.0 + load * 60.0 - 0.004 * rpm
            for _ in range(2000):
                rpm += (tq * 0.002) * 60.0 / 0.195
                rpm = rpm.clamp(0, 7000)
            print(f"[SWEEP] {n_instances} instances done, rpm "
                  f"mean={rpm.mean():.0f} std={rpm.std():.0f}")
            return
        except ImportError:
            print("[SWEEP] torch unavailable -> CPU multiprocessing fallback")
    from multiprocessing import Pool
    def one(_):
        e = N20PhysicsEngine(warm=True)
        e.set_mode("IDLE")
        s = e.run_to_steady(40.0)
        return (s.state.rpm, s.state.manifold_pressure_hpa,
                s.state.rail_pressure_mpa)
    with Pool(min(n_instances, os.cpu_count() or 4)) as pool:
        rows = pool.map(one, range(n_instances))
    rpms = [r[0] for r in rows]
    print(f"[SWEEP] {n_instances} full-physics instances: rpm mean "
          f"{sum(rpms)/len(rpms):.1f} min {min(rpms):.1f} max {max(rpms):.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17901)
    ap.add_argument("--mode", default="IDLE")
    ap.add_argument("--control-mode", choices=("standin", "firmware"), default="standin")
    ap.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--baseline-compare", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--sweep", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return run_self_test()
    if a.baseline_compare:
        return baseline_compare()
    if a.sweep:
        sweep(a.sweep, a.gpu)
        return 0
    eng = N20PhysicsEngine(warm=not a.cold, control_mode=a.control_mode)
    eng.set_mode(a.mode)
    serve(eng, a.host, a.port, prewarm=a.prewarm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
