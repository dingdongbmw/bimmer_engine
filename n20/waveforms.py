"""Phase 1 Real-Time 50 Hz BMW N20B20O0 Mock Engine & JSON-over-TCP Server.

Simulates the BMW F30 328i N20B20O0 (Valvetronic III, Dual-VANOS, Bosch HDEV5.2
DI HPFP, twin-scroll turbo) at 50 Hz and synthesizes 1-to-1 TC1797 hardware
sensor waveforms, expected actuator waveforms, and BMW F30 PT-CAN / PT-CAN2 /
FlexRay inter-ECU frames according to `n20_waveform_contract.py`.

Exposes a 4-byte big-endian length-prefixed JSON-over-TCP control & snapshot
server on `127.0.0.1:17900`.

Stdlib only (Python 3.10+).
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import socketserver
import struct
import sys
import threading
import time
from typing import Any

from waveform_contract import (
    ADC_MAX_12BIT,
    CAM_EXHAUST_BASE_WINDOWS_DEG,
    CAM_INTAKE_BASE_WINDOWS_DEG,
    CRANK_DEG_PER_TOOTH,
    CRANK_TEETH_TOTAL,
    CYCLE_DEG,
    INTER_ECU_FRAME_CATALOG,
    N20_FIRING_ORDER,
    STM_FREQ_HZ,
    InterEcuCanBusState,
    InterEcuCanFrame,
    N20ActuatorWaveforms,
    N20EngineState,
    N20SensorWaveforms,
    N20WaveformSnapshot,
    OperatingMode,
    clamp,
    linear_sensor_to_adc12,
    ntc_temp_c_to_adc12,
    volts_to_adc12,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 17900
SIM_HZ = 50.0
SIM_DT = 1.0 / SIM_HZ
MAX_TCP_FRAME_BYTES = 1_048_576  # 1 MiB safety cap

# ZF 8HP45 gear ratios (BMW F30 328i) & driveline constants
ZF8HP45_RATIOS: dict[int, float] = {
    0: 0.0,
    1: 4.714,
    2: 3.143,
    3: 2.106,
    4: 1.667,
    5: 1.285,
    6: 1.000,
    7: 0.839,
    8: 0.667,
}
FINAL_DRIVE_RATIO = 3.15
TIRE_CIRCUMFERENCE_M = 2.05

# Startup sequence durations
KL15_PRIME_DURATION_S = 0.20
CRANKING_DURATION_S = 1.20


def _lag(current: float, target: float, dt: float, tau: float) -> float:
    """First-order exponential smoothing step."""
    if tau <= 1e-6:
        return target
    alpha = 1.0 - math.exp(-dt / tau)
    return current + alpha * (target - current)


def _shift_cam_windows(
    base_windows: tuple[tuple[float, float], ...],
    vanos_deg: float,
) -> list[float]:
    """Shift 4-window BMW Hall rotor edges by VANOS phase (deg crank) in [0, 720)."""
    edges: list[float] = []
    for rise_deg, fall_deg in base_windows:
        edges.append(round((rise_deg - vanos_deg) % CYCLE_DEG, 3))
        edges.append(round((fall_deg - vanos_deg) % CYCLE_DEG, 3))
    return edges


def compute_sensor_waveforms(state: N20EngineState) -> N20SensorWaveforms:
    """Synthesize TC1797 1-to-1 hardware sensor waveforms from physical state."""
    if state.rpm > 1.0:
        # 60 teeth/rev => 1 tooth = (60e6 / rpm) / 60 = 1_000_000 / rpm microseconds
        tooth_period_us = 1_000_000.0 / state.rpm
        tooth_stm_ticks = int(round(tooth_period_us * (STM_FREQ_HZ / 1_000_000.0)))
        gap_period_us = tooth_period_us * 3.0  # 2 missing teeth = 3 tooth intervals (18 deg)
        gap_stm_ticks = int(round(gap_period_us * (STM_FREQ_HZ / 1_000_000.0)))
    else:
        tooth_period_us = 0.0
        tooth_stm_ticks = 0
        gap_period_us = 0.0
        gap_stm_ticks = 0

    tooth_index = int((state.crank_angle_deg % 360.0) / CRANK_DEG_PER_TOOTH) % CRANK_TEETH_TOTAL

    cam_in = _shift_cam_windows(CAM_INTAKE_BASE_WINDOWS_DEG, state.vanos_intake_deg)
    cam_ex = _shift_cam_windows(CAM_EXHAUST_BASE_WINDOWS_DEG, -state.vanos_exhaust_deg)

    # ADC0: primary air/pressure/rail/battery channels
    adc0 = {
        "maf": linear_sensor_to_adc12(state.maf_kgh, 0.0, 650.0, 0.5, 4.5),
        "tmap_boost": linear_sensor_to_adc12(state.boost_pressure_hpa, 200.0, 2500.0, 0.5, 4.5),
        "map_manifold": linear_sensor_to_adc12(state.manifold_pressure_hpa, 200.0, 2500.0, 0.5, 4.5),
        "rail_pressure": linear_sensor_to_adc12(state.rail_pressure_mpa, 0.0, 25.0, 0.5, 4.5),
        "battery_v": volts_to_adc12(state.battery_v * (4.0 / 18.0)),  # 4:18 divider
    }

    # ADC1: Bosch NTC temperature sensors (hotter => lower resistance => lower ADC count)
    adc1 = {
        "ect": ntc_temp_c_to_adc12(state.coolant_temp_c),
        "iat": ntc_temp_c_to_adc12(state.intake_air_temp_c),
        "oil_temp": ntc_temp_c_to_adc12(state.oil_temp_c),
        "ambient_temp": ntc_temp_c_to_adc12(state.ambient_temp_c),
    }

    # ADC2: dual redundant pedal/throttle sensors & Bosch LSU 4.9 wideband
    pedal_v1 = 0.75 + (clamp(state.pedal_pct, 0.0, 100.0) / 100.0) * 3.55
    pedal_v2 = pedal_v1 * 0.5
    thr_v1 = 0.50 + (clamp(state.throttle_pct, 0.0, 100.0) / 100.0) * 4.00
    thr_v2 = 5.00 - thr_v1  # opposing redundant potentiometer
    # LSU 4.9: Nernst cell held at ~0.45 V (lambda=1), pump current ~2.5 V at lambda=1
    lsu_ip_v = clamp(2.5 + (state.lambda_actual - 1.0) * 3.0, 0.2, 4.8)
    lsu_un_v = 0.45 if state.kl15 else 0.0
    adc2 = {
        "pedal_1": volts_to_adc12(pedal_v1),
        "pedal_2": volts_to_adc12(pedal_v2),
        "throttle_1": volts_to_adc12(thr_v1),
        "throttle_2": volts_to_adc12(thr_v2),
        "lsu49_ip": volts_to_adc12(lsu_ip_v),
        "lsu49_un": volts_to_adc12(lsu_un_v),
    }

    # FADC: 4-cyl knock sensor piezo voltage (0..5 V -> 0..4095)
    fadc_knock = [volts_to_adc12(v) for v in state.knock_v]

    return N20SensorWaveforms(
        crank_60_2_tooth_period_us=round(tooth_period_us, 3),
        crank_60_2_tooth_period_stm_ticks=tooth_stm_ticks,
        crank_60_2_gap_period_us=round(gap_period_us, 3),
        crank_60_2_gap_stm_ticks=gap_stm_ticks,
        crank_60_2_tooth_index=tooth_index,
        cam_intake_edges_deg=cam_in,
        cam_exhaust_edges_deg=cam_ex,
        adc0_raw_12bit=adc0,
        adc1_raw_12bit=adc1,
        adc2_raw_12bit=adc2,
        fadc_knock_12bit=fadc_knock,
    )


def compute_actuator_waveforms(state: N20EngineState) -> N20ActuatorWaveforms:
    """Synthesize expected TC1797 GPTA0/GPTA1/LTCA2/MSC/BSD actuator outputs."""
    running = state.rpm > 50.0 and state.kl15

    # Bosch HDEV5.2 DI injector: ~15 mg/ms @ 10 MPa, deadtime ~0.35 ms
    inj_pw: list[float] = []
    if running and state.rail_pressure_mpa > 0.5:
        flow_mg_per_ms = 15.0 * math.sqrt(state.rail_pressure_mpa / 10.0)
        for mg in state.fuel_mass_mg_stroke:
            pw = (0.35 + mg / flow_mg_per_ms) if mg > 0.1 else 0.0
            inj_pw.append(round(pw, 3))
    else:
        inj_pw = [0.0, 0.0, 0.0, 0.0]

    dwell = [round(state.coil_dwell_ms if running else 0.0, 3)] * 4
    spark = [round(state.ignition_timing_deg if running else 0.0, 2)] * 4

    # VANOS solenoid PWM: ~50% holding duty + proportional term on phase error
    if running:
        vanos_in_pwm = clamp(50.0 + (state.vanos_intake_target_deg - state.vanos_intake_deg) * 1.5, 10.0, 90.0)
        vanos_ex_pwm = clamp(50.0 + (state.vanos_exhaust_target_deg - state.vanos_exhaust_deg) * 1.5, 10.0, 90.0)
        vvt_pwm = clamp(12.0 + (state.vvt_lift_mm / 9.9) * 65.0, 0.0, 95.0)
        thr_pwm = clamp(state.throttle_pct * 0.85, 0.0, 95.0)
        # Pneumatic/electric wastegate duty: higher duty closes wastegate to build boost
        boost_over_amb = max(0.0, state.boost_pressure_hpa - state.ambient_pressure_hpa)
        wg_pwm = clamp(15.0 + (boost_over_amb / 1200.0) * 70.0, 0.0, 95.0)
        # HPFP MSV metering angle (deg cam): 15..110 deg depending on rail target & flow
        hpfp_msv = clamp(15.0 + (state.rail_target_mpa / 20.0) * 65.0 + state.fuel_flow_kgh * 0.6, 0.0, 120.0)
        # Electric water pump BSD command RPM (0..5000 RPM)
        ewp_rpm = clamp(1200.0 + max(0.0, state.coolant_temp_c - 80.0) * 120.0 + state.rel_load_pct * 10.0, 0.0, 5000.0)
    else:
        vanos_in_pwm = 0.0
        vanos_ex_pwm = 0.0
        vvt_pwm = 0.0
        thr_pwm = 0.0
        wg_pwm = 0.0
        hpfp_msv = 0.0
        ewp_rpm = 0.0

    return N20ActuatorWaveforms(
        injector_pw_ms=inj_pw,
        firing_order=list(N20_FIRING_ORDER),
        ignition_dwell_ms=dwell,
        spark_angle_btdc_deg=spark,
        vanos_in_pwm_pct=round(vanos_in_pwm, 2),
        vanos_ex_pwm_pct=round(vanos_ex_pwm, 2),
        vvt_motor_pwm_pct=round(vvt_pwm, 2),
        throttle_hbridge_pwm_pct=round(thr_pwm, 2),
        wastegate_pwm_pct=round(wg_pwm, 2),
        hpfp_msv_angle_deg=round(hpfp_msv, 2),
        ewp_bsd_rpm=round(ewp_rpm, 1),
    )


def _make_frame(key: str, payload: bytes, signals: dict[str, Any]) -> InterEcuCanFrame:
    bus, ecu, addr, fid, dlc, cycle_ms = INTER_ECU_FRAME_CATALOG[key]
    padded = (payload + b"\x00" * dlc)[:dlc]
    return InterEcuCanFrame(
        bus=bus,
        source_ecu=ecu,
        source_addr_hex=addr,
        frame_id=fid,
        dlc=dlc,
        data_hex=padded.hex().upper(),
        cycle_ms=cycle_ms,
        signals=signals,
    )


def compute_can_bus_state(
    state: N20EngineState,
    alive_counter: int,
    odometer_km: int = 84210,
    soak_timer_s: int = 3600,
) -> InterEcuCanBusState:
    """Synthesize all BMW F30 PT-CAN / PT-CAN2 / FlexRay inter-ECU frames."""
    ac = alive_counter % 15
    frames: dict[str, InterEcuCanFrame] = {}

    # --- FEM_BODY (0x40) ---
    # 0x12F: KL15 / KL50 / KL30G terminal state
    kl30g = state.kl15 or state.mode != OperatingMode.OFF
    term_bits = (0x01 if kl30g else 0) | (0x04 if state.kl15 else 0) | (0x08 if state.kl50 else 0)
    frames["FEM_BODY_0x12F"] = _make_frame(
        "FEM_BODY_0x12F",
        bytes([0x80 | ac, term_bits, 0x01 if state.kl15 else 0x00, 0xFF, 0x00, 0x00, 0x00, 0x00]),
        {"kl30g": kl30g, "kl15": state.kl15, "kl50": state.kl50, "alive": ac},
    )

    # 0x3A0: Vehicle state (PAD / Driving / Standby)
    veh_state_code = 0x0A if state.rpm > 100.0 else (0x07 if state.kl15 else 0x02)
    frames["FEM_BODY_0x3A0"] = _make_frame(
        "FEM_BODY_0x3A0",
        bytes([veh_state_code, ac, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00]),
        {"vehicle_state_code": veh_state_code, "engine_running": state.rpm > 100.0},
    )

    # 0x5C0: EWS4 / ISN authentication OK
    ews_auth_ok = state.kl15
    frames["FEM_BODY_0x5C0"] = _make_frame(
        "FEM_BODY_0x5C0",
        bytes([0x55 if ews_auth_ok else 0x00, 0xAA if ews_auth_ok else 0x00, ac, 0x01 if ews_auth_ok else 0x00, 0, 0, 0, 0]),
        {"ews4_isn_auth_ok": ews_auth_ok},
    )

    # --- EGS (0x18) ---
    # 0x0B0: Crankshaft torque request (Nm, 0.5 Nm/bit, offset +500 Nm)
    trq_raw = int(clamp(round((state.egs_torque_req_nm + 500.0) * 2.0), 0, 4095))
    frames["EGS_0x0B0"] = _make_frame(
        "EGS_0x0B0",
        struct.pack("<BHHBBB", ac, trq_raw, 0x0FFF, 0x00, 0x00, 0x00),
        {"egs_torque_req_nm": round(state.egs_torque_req_nm, 1), "torque_intervention_active": False},
    )

    # 0x1AF: Gear, turbine RPM, shift active
    turbine_rpm = state.rpm * (0.95 if state.gear > 0 else 0.0)
    turb_raw = int(clamp(round(turbine_rpm / 4.0), 0, 65535))
    frames["EGS_0x1AF"] = _make_frame(
        "EGS_0x1AF",
        struct.pack("<BBHBBBB", ac, state.gear & 0x0F, turb_raw, 0x00, 0x00, 0x00, 0x00),
        {"gear": state.gear, "turbine_rpm": round(turbine_rpm, 1), "shift_active": False},
    )

    # 0x39A: EGS status & trans oil temp (+48 deg C offset)
    trans_temp_raw = int(clamp(round(state.trans_oil_temp_c + 48.0), 0, 255))
    frames["EGS_0x39A"] = _make_frame(
        "EGS_0x39A",
        bytes([0x01 if state.kl15 else 0x00, trans_temp_raw, ac, 0x00, 0x00, 0x00, 0x00, 0x00]),
        {"egs_ok": state.kl15, "trans_oil_temp_c": round(state.trans_oil_temp_c, 1)},
    )

    # 0x3FD: Selector display (P / R / N / D)
    selector = "D" if state.gear > 0 else "P"
    sel_code = {"P": 0x20, "R": 0x40, "N": 0x60, "D": 0x80}[selector]
    frames["EGS_0x3FD"] = _make_frame(
        "EGS_0x3FD",
        bytes([0x00, ac, sel_code, state.gear & 0x0F, 0x00, 0x00, 0x00, 0x00]),
        {"selector": selector, "gear": state.gear},
    )

    # --- DSC (0x29, FlexRay) ---
    # 55.3.4: Vehicle speed km/h (0.015625 km/h per bit = 1/64)
    spd_raw = int(clamp(round(state.vehicle_speed_kmh * 64.0), 0, 65535))
    frames["DSC_55.3.4"] = _make_frame(
        "DSC_55.3.4",
        struct.pack("<BBHBBBB", 0x00, ac, spd_raw, 0x01, 0x00, 0x00, 0x00),
        {"vehicle_speed_kmh": round(state.vehicle_speed_kmh, 2)},
    )

    # 46.1.2: 4x wheel speeds (km/h * 16)
    whl_raw = int(clamp(round(state.vehicle_speed_kmh * 16.0), 0, 65535))
    frames["DSC_46.1.2"] = _make_frame(
        "DSC_46.1.2",
        struct.pack("<HHHH", whl_raw, whl_raw, whl_raw, whl_raw),
        {
            "wheel_fl_kmh": round(state.vehicle_speed_kmh, 2),
            "wheel_fr_kmh": round(state.vehicle_speed_kmh, 2),
            "wheel_rl_kmh": round(state.vehicle_speed_kmh, 2),
            "wheel_rr_kmh": round(state.vehicle_speed_kmh, 2),
        },
    )

    # 58.1.4: DSC torque intervention = inactive
    frames["DSC_58.1.4"] = _make_frame(
        "DSC_58.1.4",
        bytes([0x00, ac, 0x00, 0xFF, 0x0F, 0x00, 0x00, 0x00]),
        {"dsc_torque_intervention_active": False},
    )

    # --- EKPM2 (0x17, PT-CAN2) ---
    # 0x335: LP fuel pump OK, ~500 kPa (2 kPa/bit)
    lp_ok = state.lp_fuel_pressure_kpa >= 350.0
    lp_raw = int(clamp(round(state.lp_fuel_pressure_kpa / 2.0), 0, 255))
    frames["EKPM2_0x335"] = _make_frame(
        "EKPM2_0x335",
        bytes([0x01 if lp_ok else 0x00, lp_raw, ac, 0x00, 0x00, 0x00, 0x00, 0x00]),
        {"ekpm2_ok": lp_ok, "lp_fuel_pressure_kpa": round(state.lp_fuel_pressure_kpa, 1)},
    )

    # --- KOMBI (0x60) ---
    # 0x330: Odometer km (3-byte LE)
    odo_bytes = odometer_km.to_bytes(3, "little", signed=False)
    frames["KOMBI_0x330"] = _make_frame(
        "KOMBI_0x330",
        odo_bytes + bytes([ac, 0x00, 0x00, 0x00, 0x00]),
        {"odometer_km": odometer_km},
    )

    # 0x328: Relative soak timer (seconds, 4-byte LE)
    frames["KOMBI_0x328"] = _make_frame(
        "KOMBI_0x328",
        struct.pack("<IBBBB", soak_timer_s, ac, 0x00, 0x00, 0x00),
        {"soak_timer_s": soak_timer_s},
    )

    # --- ICM (0x1C, FlexRay) ---
    # 272.4.8: Driving experience mode (COMFORT = 0x04)
    frames["ICM_272.4.8"] = _make_frame(
        "ICM_272.4.8",
        bytes([0x00, ac, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00]),
        {"drive_mode": "COMFORT", "drive_mode_code": 4},
    )

    # 55.0.2: Longitudinal & lateral acceleration (0.0 g -> 0x8000 offset)
    frames["ICM_55.0.2"] = _make_frame(
        "ICM_55.0.2",
        struct.pack("<BBHHH", 0x00, ac, 0x8000, 0x8000, 0x0000),
        {"long_accel_g": 0.0, "lat_accel_g": 0.0},
    )

    # --- IHKA3 (0x78) ---
    # 0x2F9: A/C off / minimal torque load (0 Nm)
    frames["IHKA3_0x2F9"] = _make_frame(
        "IHKA3_0x2F9",
        bytes([0x00, 0x00, ac, 0x00, 0x00, 0x00, 0x00, 0x00]),
        {"ac_compressor_on": False, "ac_torque_nm": 0.0},
    )

    return InterEcuCanBusState(alive_counter=ac, frames=frames)


class N20MockEngine:
    """Real-time 50 Hz Phase 1 N20B20O0 engine simulator."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state = N20EngineState()
        self._tick: int = 0
        self._sim_time_s: float = 0.0
        self._alive_counter: int = 0
        self._startup_active: bool = False
        self._startup_elapsed_s: float = 0.0

        self._running_loop = False
        self._loop_thread: threading.Thread | None = None

    @property
    def state(self) -> N20EngineState:
        with self._lock:
            return N20EngineState.from_dict(self._state.to_dict())

    def set_mode(self, mode: OperatingMode | str) -> N20EngineState:
        m = OperatingMode(mode) if isinstance(mode, str) else mode
        with self._lock:
            self._startup_active = False
            self._state.mode = m
            if m == OperatingMode.OFF:
                self._state.pedal_pct = 0.0
                self._state.gear = 0
            elif m == OperatingMode.KL15_ON:
                self._state.pedal_pct = 0.0
            elif m == OperatingMode.CRANKING:
                self._state.pedal_pct = 0.0
            elif m == OperatingMode.IDLE:
                self._state.pedal_pct = 0.0
            elif m == OperatingMode.PART_LOAD:
                if self._state.pedal_pct < 15.0 or self._state.pedal_pct >= 85.0:
                    self._state.pedal_pct = 35.0
                if self._state.gear == 0:
                    self._state.gear = 3
            elif m == OperatingMode.WOT:
                self._state.pedal_pct = 100.0
                if self._state.gear == 0:
                    self._state.gear = 4
            return N20EngineState.from_dict(self._state.to_dict())

    def set_pedal(self, pedal_pct: float) -> N20EngineState:
        pct = clamp(float(pedal_pct), 0.0, 100.0)
        with self._lock:
            self._state.pedal_pct = pct
            if self._state.mode in (OperatingMode.IDLE, OperatingMode.PART_LOAD, OperatingMode.WOT):
                if pct < 2.0:
                    self._state.mode = OperatingMode.IDLE
                elif pct >= 85.0:
                    self._state.mode = OperatingMode.WOT
                else:
                    self._state.mode = OperatingMode.PART_LOAD
            return N20EngineState.from_dict(self._state.to_dict())

    def set_gear(self, gear: int) -> N20EngineState:
        g = int(clamp(float(gear), 0.0, 8.0))
        with self._lock:
            self._state.gear = g
            return N20EngineState.from_dict(self._state.to_dict())

    def start_engine(self) -> N20EngineState:
        """Initiate realistic KL15_ON -> CRANKING (~1.2 s) -> IDLE startup sequence."""
        with self._lock:
            if self._state.mode in (OperatingMode.IDLE, OperatingMode.PART_LOAD, OperatingMode.WOT):
                return N20EngineState.from_dict(self._state.to_dict())
            self._startup_active = True
            self._startup_elapsed_s = 0.0
            self._state.mode = OperatingMode.KL15_ON
            self._state.pedal_pct = 0.0
            return N20EngineState.from_dict(self._state.to_dict())

    def step(self, dt: float = SIM_DT) -> N20WaveformSnapshot:
        """Advance engine physics by `dt` seconds and return a full snapshot."""
        with self._lock:
            self._tick += 1
            self._sim_time_s += dt
            self._alive_counter = (self._alive_counter + 1) % 15
            s = self._state

            # Startup sequence state machine: KL15_ON -> CRANKING -> IDLE
            if self._startup_active:
                self._startup_elapsed_s += dt
                if self._startup_elapsed_s < KL15_PRIME_DURATION_S:
                    s.mode = OperatingMode.KL15_ON
                elif self._startup_elapsed_s < (KL15_PRIME_DURATION_S + CRANKING_DURATION_S):
                    s.mode = OperatingMode.CRANKING
                else:
                    s.mode = OperatingMode.IDLE
                    self._startup_active = False

            t = self._sim_time_s
            amb_p = 1013.25
            s.ambient_pressure_hpa = amb_p
            s.ambient_temp_c = 22.0

            # Compute mode targets
            if s.mode == OperatingMode.OFF:
                s.kl15 = False
                s.kl50 = False
                tgt_rpm = 0.0
                tgt_boost = amb_p
                tgt_map = amb_p
                tgt_rail = 0.5
                tgt_lp = 0.0
                tgt_thr = 5.0
                tgt_lift = 0.35
                tgt_vanos_in = 0.0
                tgt_vanos_ex = 0.0
                tgt_lam = 1.000
                tgt_ign = 0.0
                tgt_dwell = 0.0
                tgt_batt = 12.4
                tgt_iat = 28.0
                tgt_coolant = 90.0
                tgt_oil = 95.0
                tgt_maf = 0.0
                tgt_rel_load = 0.0
                tgt_sae_load = 0.0
                tgt_torque = 0.0
                rpm_tau = 0.15

            elif s.mode == OperatingMode.KL15_ON:
                s.kl15 = True
                s.kl50 = False
                tgt_rpm = 0.0
                tgt_boost = amb_p
                tgt_map = amb_p
                tgt_rail = 0.5
                tgt_lp = 500.0
                tgt_thr = 6.0
                tgt_lift = 0.35
                tgt_vanos_in = 0.0
                tgt_vanos_ex = 0.0
                tgt_lam = 1.000
                tgt_ign = 0.0
                tgt_dwell = 0.0
                tgt_batt = 12.2
                tgt_iat = 30.0
                tgt_coolant = 90.0
                tgt_oil = 95.0
                tgt_maf = 0.0
                tgt_rel_load = 0.0
                tgt_sae_load = 0.0
                tgt_torque = 0.0
                rpm_tau = 0.15

            elif s.mode == OperatingMode.CRANKING:
                s.kl15 = True
                s.kl50 = True
                # Starter cranking at 240 RPM with realistic 4-cyl compression ripple
                crank_ripple = 10.0 * math.sin(2.0 * math.pi * 8.0 * t)
                tgt_rpm = 240.0 + crank_ripple
                tgt_boost = amb_p
                tgt_map = 860.0
                tgt_rail = 5.0
                tgt_lp = 500.0
                tgt_thr = 35.0
                tgt_lift = 1.80
                tgt_vanos_in = 0.0
                tgt_vanos_ex = 0.0
                tgt_lam = 0.880
                tgt_ign = 5.0
                tgt_dwell = 3.8
                tgt_batt = 10.8
                tgt_iat = 31.0
                tgt_coolant = 90.0
                tgt_oil = 95.0
                tgt_maf = 5.5
                tgt_rel_load = 28.0
                tgt_sae_load = 22.0
                tgt_torque = 15.0
                rpm_tau = 0.12

            elif s.mode == OperatingMode.IDLE:
                s.kl15 = True
                s.kl50 = False
                # Smooth realistic +/- 7 RPM micro-jitter around 750 RPM
                jitter = (
                    4.2 * math.sin(2.0 * math.pi * 0.73 * t)
                    + 2.1 * math.sin(2.0 * math.pi * 1.91 * t + 0.8)
                    + 0.7 * math.sin(2.0 * math.pi * 4.30 * t + 1.9)
                )
                tgt_rpm = 750.0 + jitter
                tgt_boost = 1015.0  # slightly above 1013 hPa ambient pre-throttle (pvd_w)
                # N20 uses Valvetronic III (0.35 mm lift) for idle load control so
                # throttle plate stays mostly open and post-throttle MAP stays ~950 hPa
                tgt_map = 950.0
                tgt_rail = 5.0
                tgt_lp = 500.0
                tgt_thr = 82.0
                tgt_lift = 0.35
                tgt_vanos_in = 2.0
                tgt_vanos_ex = -2.0
                tgt_lam = 1.000 + 0.003 * math.sin(2.0 * math.pi * 1.1 * t)
                tgt_ign = 9.0 + 0.5 * math.cos(2.0 * math.pi * 0.73 * t)
                tgt_dwell = 2.4
                tgt_batt = 13.9
                tgt_iat = 32.0
                tgt_coolant = 90.0
                tgt_oil = 95.0
                tgt_maf = 9.6
                tgt_rel_load = 18.0
                tgt_sae_load = 16.0
                tgt_torque = 22.0
                rpm_tau = 0.22

            elif s.mode == OperatingMode.PART_LOAD:
                s.kl15 = True
                s.kl50 = False
                frac = clamp((s.pedal_pct - 2.0) / 83.0, 0.0, 1.0)
                tgt_rpm = 1400.0 + frac * 3100.0
                tgt_boost = amb_p + 150.0 + frac * 650.0  # ~1163..1813 hPa
                tgt_map = tgt_boost - 35.0
                tgt_rail = 8.0 + frac * 8.0  # 8..16 MPa
                tgt_lp = 500.0
                tgt_thr = 88.0 + frac * 11.0
                tgt_lift = 2.5 + frac * 6.0  # 2.5..8.5 mm
                tgt_vanos_in = 15.0 + frac * 20.0
                tgt_vanos_ex = -8.0 - frac * 14.0
                tgt_lam = 1.000 - (0.04 * max(0.0, frac - 0.7) / 0.3)
                tgt_ign = 24.0 - frac * 8.0
                tgt_dwell = 2.6
                tgt_batt = 14.1
                tgt_iat = 34.0 + frac * 10.0
                tgt_coolant = 92.0
                tgt_oil = 100.0 + frac * 6.0
                tgt_maf = 45.0 + frac * 260.0
                tgt_rel_load = 45.0 + frac * 90.0
                tgt_sae_load = 38.0 + frac * 48.0
                tgt_torque = 95.0 + frac * 185.0
                rpm_tau = 0.40

            else:  # OperatingMode.WOT
                s.kl15 = True
                s.kl50 = False
                tgt_rpm = 6500.0
                tgt_boost = amb_p + 1200.0  # 1.2 bar boost = 2213.25 hPa
                tgt_map = tgt_boost - 30.0
                tgt_rail = 20.0
                tgt_lp = 500.0
                tgt_thr = 100.0
                tgt_lift = 9.9
                tgt_vanos_in = 38.0
                tgt_vanos_ex = -24.0
                tgt_lam = 0.850
                tgt_ign = 13.5
                tgt_dwell = 2.8
                tgt_batt = 14.2
                tgt_iat = 48.0
                tgt_coolant = 94.0
                tgt_oil = 108.0
                tgt_maf = 580.0
                tgt_rel_load = 185.0
                tgt_sae_load = 98.0
                tgt_torque = 350.0
                rpm_tau = 0.45

            # Smooth state evolution
            s.target_rpm = round(tgt_rpm, 2)
            s.rpm = _lag(s.rpm, tgt_rpm, dt, rpm_tau)
            if s.mode in (OperatingMode.OFF, OperatingMode.KL15_ON) and s.rpm < 2.0:
                s.rpm = 0.0

            # Advance crankshaft angle (0..720 deg 4-stroke cycle)
            s.crank_angle_deg = (s.crank_angle_deg + (s.rpm * 6.0 * dt)) % CYCLE_DEG

            s.boost_pressure_hpa = _lag(s.boost_pressure_hpa, tgt_boost, dt, 0.25)
            s.manifold_pressure_hpa = _lag(s.manifold_pressure_hpa, tgt_map, dt, 0.12)
            s.rail_target_mpa = tgt_rail
            s.rail_pressure_mpa = _lag(s.rail_pressure_mpa, tgt_rail, dt, 0.18)
            s.lp_fuel_pressure_kpa = _lag(s.lp_fuel_pressure_kpa, tgt_lp, dt, 0.08)

            s.throttle_pct = _lag(s.throttle_pct, tgt_thr, dt, 0.06)
            s.vvt_lift_mm = _lag(s.vvt_lift_mm, tgt_lift, dt, 0.08)
            # Valvetronic eccentric shaft angle maps 0.3..9.9 mm -> ~6..180 deg
            s.vvt_eccentric_deg = round(6.0 + ((s.vvt_lift_mm - 0.3) / 9.6) * 174.0, 2)

            s.vanos_intake_target_deg = tgt_vanos_in
            s.vanos_exhaust_target_deg = tgt_vanos_ex
            s.vanos_intake_deg = _lag(s.vanos_intake_deg, tgt_vanos_in, dt, 0.15)
            s.vanos_exhaust_deg = _lag(s.vanos_exhaust_deg, tgt_vanos_ex, dt, 0.15)

            s.lambda_target = tgt_lam
            s.lambda_actual = _lag(s.lambda_actual, tgt_lam, dt, 0.10)
            s.stft_factor = round(1.0 + (s.lambda_target - s.lambda_actual) * 0.25, 4)

            s.ignition_timing_deg = _lag(s.ignition_timing_deg, tgt_ign, dt, 0.10)
            s.coil_dwell_ms = _lag(s.coil_dwell_ms, tgt_dwell, dt, 0.08)
            s.battery_v = _lag(s.battery_v, tgt_batt, dt, 0.15)
            s.intake_air_temp_c = _lag(s.intake_air_temp_c, tgt_iat, dt, 0.80)
            s.coolant_temp_c = _lag(s.coolant_temp_c, tgt_coolant, dt, 2.0)
            s.oil_temp_c = _lag(s.oil_temp_c, tgt_oil, dt, 3.0)

            s.maf_kgh = _lag(s.maf_kgh, tgt_maf, dt, 0.15)
            s.rel_load_pct = _lag(s.rel_load_pct, tgt_rel_load, dt, 0.15)
            s.sae_load_pct = _lag(s.sae_load_pct, tgt_sae_load, dt, 0.15)
            s.clutch_torque_nm = _lag(s.clutch_torque_nm, tgt_torque, dt, 0.18)
            s.egs_torque_req_nm = s.clutch_torque_nm

            # Fuel flow & per-cylinder fuel mass (mg/stroke)
            if s.rpm > 50.0 and s.maf_kgh > 0.1:
                s.fuel_flow_kgh = s.maf_kgh / (14.7 * max(0.65, s.lambda_actual))
                strokes_per_sec = (s.rpm / 60.0) * 2.0  # 4-cyl 4-stroke = 2 intake strokes/rev
                base_mg = (s.fuel_flow_kgh * 1_000_000.0 / 3600.0) / strokes_per_sec
                # Subtle +/-1% cylinder-to-cylinder trim realism
                trims = (1.000, 0.996, 1.004, 0.998)
                s.fuel_mass_mg_stroke = [round(base_mg * tr, 3) for tr in trims]
            else:
                s.fuel_flow_kgh = 0.0
                s.fuel_mass_mg_stroke = [0.0, 0.0, 0.0, 0.0]

            # Vehicle speed from gear & RPM
            ratio = ZF8HP45_RATIOS.get(s.gear, 0.0)
            if ratio > 0.0 and s.rpm > 50.0:
                tgt_speed = (s.rpm / (ratio * FINAL_DRIVE_RATIO)) * TIRE_CIRCUMFERENCE_M * 0.06
            else:
                tgt_speed = 0.0
            s.vehicle_speed_kmh = _lag(s.vehicle_speed_kmh, tgt_speed, dt, 0.30)

            # Knock sensor piezo baseline + realistic high-RPM mechanical noise
            if s.rpm > 50.0:
                base_kv = 0.06 + (s.rpm / 6500.0) * 0.42 + (s.rel_load_pct / 185.0) * 0.25
                s.knock_v = [
                    round(clamp(base_kv * (0.95 + 0.05 * math.sin(t * 7.0 + i * 1.4)), 0.02, 4.5), 4)
                    for i in range(4)
                ]
            else:
                s.knock_v = [0.02, 0.02, 0.02, 0.02]

            return self._build_snapshot_locked()

    def snapshot(self) -> N20WaveformSnapshot:
        with self._lock:
            return self._build_snapshot_locked()

    def _build_snapshot_locked(self) -> N20WaveformSnapshot:
        state_copy = N20EngineState.from_dict(self._state.to_dict())
        sensors = compute_sensor_waveforms(state_copy)
        actuators = compute_actuator_waveforms(state_copy)
        can_bus = compute_can_bus_state(state_copy, self._alive_counter)
        return N20WaveformSnapshot(
            state=state_copy,
            sensors=sensors,
            actuators=actuators,
            can_bus=can_bus,
            tick=self._tick,
            timestamp_s=round(self._sim_time_s, 4),
        )

    def start_loop(self) -> None:
        if self._running_loop:
            return
        self._running_loop = True
        self._loop_thread = threading.Thread(target=self._run_loop, name="n20-sim-50hz", daemon=True)
        self._loop_thread.start()

    def stop_loop(self) -> None:
        self._running_loop = False
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=1.0)
            self._loop_thread = None

    def _run_loop(self) -> None:
        next_t = time.perf_counter()
        while self._running_loop:
            self.step(SIM_DT)
            next_t += SIM_DT
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_t = time.perf_counter()


# --- 4-byte BE length-prefixed JSON-over-TCP framing ---

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Connection closed")
        buf.extend(chunk)
    return bytes(buf)


def send_json_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_json_frame(sock: socket.socket) -> dict[str, Any]:
    header = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", header)
    if length <= 0 or length > MAX_TCP_FRAME_BYTES:
        raise ValueError(f"Invalid frame length: {length}")
    body = _recv_exact(sock, length)
    obj = json.loads(body.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("JSON frame must be an object")
    return obj


def tcp_rpc(host: str, port: int, request: dict[str, Any], timeout: float = 2.0) -> dict[str, Any]:
    """Client helper for one-shot 4-byte BE length-prefixed JSON RPC."""
    with socket.create_connection((host, port), timeout=timeout) as sock:
        send_json_frame(sock, request)
        return recv_json_frame(sock)


class _N20TcpHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        engine: N20MockEngine = self.server.engine  # type: ignore[attr-defined]
        sock: socket.socket = self.request
        while True:
            try:
                req = recv_json_frame(sock)
            except EOFError:
                break
            except Exception as exc:
                try:
                    send_json_frame(sock, {"ok": False, "error": str(exc)})
                except OSError:
                    pass
                break

            resp = self._dispatch(engine, req)
            try:
                send_json_frame(sock, resp)
            except OSError:
                break

    @staticmethod
    def _dispatch(engine: N20MockEngine, req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        try:
            if cmd == "snapshot":
                return engine.snapshot().to_dict()
            if cmd == "set_mode":
                st = engine.set_mode(str(req["mode"]))
                return {"ok": True, "mode": st.mode.value}
            if cmd == "set_pedal":
                st = engine.set_pedal(float(req["pedal_pct"]))
                return {"ok": True, "pedal_pct": st.pedal_pct, "mode": st.mode.value}
            if cmd == "set_gear":
                st = engine.set_gear(int(req["gear"]))
                return {"ok": True, "gear": st.gear}
            if cmd == "start_engine":
                st = engine.start_engine()
                return {"ok": True, "mode": st.mode.value}
            return {"ok": False, "error": f"Unknown command: {cmd!r}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


class N20TcpServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str, port: int, engine: N20MockEngine) -> None:
        self.engine = engine
        super().__init__((host, port), _N20TcpHandler)


# --- Self-test ---

def _assert_adc_dict_valid(adc_map: dict[str, int], label: str) -> None:
    assert len(adc_map) > 0, f"{label} must not be empty"
    for name, val in adc_map.items():
        assert isinstance(val, int), f"{label}.{name} must be int, got {type(val)}"
        assert 0 <= val <= ADC_MAX_12BIT, f"{label}.{name}={val} out of 12-bit range"


def _assert_snapshot_valid(snap: N20WaveformSnapshot, label: str) -> None:
    s = snap.state
    w = snap.sensors
    a = snap.actuators
    c = snap.can_bus

    # JSON round-trip check
    rt = N20WaveformSnapshot.from_json(snap.to_json())
    assert rt.state.mode == s.mode, f"[{label}] JSON round-trip mode mismatch"
    assert abs(rt.state.rpm - s.rpm) < 1e-6, f"[{label}] JSON round-trip RPM mismatch"

    # 60-2 crank tooth math check
    if s.rpm > 1.0:
        expected_us = 1_000_000.0 / s.rpm
        assert abs(w.crank_60_2_tooth_period_us - expected_us) < 0.05, (
            f"[{label}] tooth period mismatch: {w.crank_60_2_tooth_period_us} vs {expected_us}"
        )
        expected_ticks = int(round(expected_us * 90.0))
        assert abs(w.crank_60_2_tooth_period_stm_ticks - expected_ticks) <= 1, (
            f"[{label}] STM ticks mismatch"
        )
        assert abs(w.crank_60_2_gap_period_us - 3.0 * expected_us) < 0.15, (
            f"[{label}] gap period must be 3x tooth period"
        )
    else:
        assert w.crank_60_2_tooth_period_us == 0.0
        assert w.crank_60_2_tooth_period_stm_ticks == 0

    # 4-window cam edges (8 edges in [0, 720))
    assert len(w.cam_intake_edges_deg) == 8 and len(w.cam_exhaust_edges_deg) == 8
    assert all(0.0 <= e < 720.0 for e in w.cam_intake_edges_deg)
    assert all(0.0 <= e < 720.0 for e in w.cam_exhaust_edges_deg)

    # 12-bit ADC ranges
    _assert_adc_dict_valid(w.adc0_raw_12bit, f"{label}.adc0")
    _assert_adc_dict_valid(w.adc1_raw_12bit, f"{label}.adc1")
    _assert_adc_dict_valid(w.adc2_raw_12bit, f"{label}.adc2")
    assert len(w.fadc_knock_12bit) == 4 and all(0 <= v <= ADC_MAX_12BIT for v in w.fadc_knock_12bit)

    # 4-cyl actuators & firing order
    assert a.firing_order == [1, 3, 4, 2]
    assert len(a.injector_pw_ms) == 4
    assert len(a.ignition_dwell_ms) == 4
    assert len(a.spark_angle_btdc_deg) == 4

    # All 16 BMW F30 CAN / FlexRay frames present & valid hex
    assert set(c.frames.keys()) == set(INTER_ECU_FRAME_CATALOG.keys()), (
        f"[{label}] missing CAN/FlexRay frames"
    )
    for k, frame in c.frames.items():
        assert len(frame.data_hex) == frame.dlc * 2, f"[{label}] bad DLC hex len for {k}"
        bytes.fromhex(frame.data_hex)


def run_self_test() -> int:
    eng = N20MockEngine()
    records: list[tuple[str, N20WaveformSnapshot]] = []

    # 1. OFF state
    snap_off = eng.step(SIM_DT)
    _assert_snapshot_valid(snap_off, "OFF")
    assert snap_off.state.mode == OperatingMode.OFF
    assert snap_off.state.rpm == 0.0
    assert not snap_off.state.kl15 and not snap_off.state.kl50
    records.append(("OFF", snap_off))

    # 2. start_engine() -> KL15_ON -> CRANKING (~1.2 s) -> IDLE
    eng.start_engine()
    snap_kl15 = eng.step(SIM_DT)
    _assert_snapshot_valid(snap_kl15, "KL15_ON")
    assert snap_kl15.state.mode == OperatingMode.KL15_ON
    assert snap_kl15.state.kl15 and not snap_kl15.state.kl50
    records.append(("KL15_ON", snap_kl15))

    # Advance into CRANKING (~0.8 s total -> 0.6 s into cranking)
    for _ in range(40):
        snap_crank = eng.step(SIM_DT)
    _assert_snapshot_valid(snap_crank, "CRANKING")
    assert snap_crank.state.mode == OperatingMode.CRANKING
    assert snap_crank.state.kl15 and snap_crank.state.kl50
    assert 200.0 <= snap_crank.state.rpm <= 280.0, f"Unexpected crank RPM: {snap_crank.state.rpm}"
    assert snap_crank.state.battery_v < 11.5
    records.append(("CRANKING", snap_crank))

    # Finish cranking and settle into IDLE (3.0 s)
    for _ in range(150):
        snap_idle = eng.step(SIM_DT)
    _assert_snapshot_valid(snap_idle, "IDLE")
    assert snap_idle.state.mode == OperatingMode.IDLE
    assert snap_idle.state.kl15 and not snap_idle.state.kl50
    assert 735.0 <= snap_idle.state.rpm <= 765.0, f"Unexpected idle RPM: {snap_idle.state.rpm}"
    assert 935.0 <= snap_idle.state.manifold_pressure_hpa <= 965.0, (
        f"Expected Valvetronic idle MAP ~950 hPa, got {snap_idle.state.manifold_pressure_hpa}"
    )
    assert 0.30 <= snap_idle.state.vvt_lift_mm <= 0.45
    assert 4.8 <= snap_idle.state.rail_pressure_mpa <= 5.2
    assert 0.98 <= snap_idle.state.lambda_actual <= 1.02
    assert 13.7 <= snap_idle.state.battery_v <= 14.1
    assert snap_idle.can_bus.frames["FEM_BODY_0x5C0"].signals["ews4_isn_auth_ok"] is True
    assert snap_idle.can_bus.frames["EKPM2_0x335"].signals["ekpm2_ok"] is True
    records.append(("IDLE", snap_idle))

    # 3. PART_LOAD (45% pedal, gear 3)
    eng.set_gear(3)
    eng.set_pedal(45.0)
    for _ in range(150):
        snap_part = eng.step(SIM_DT)
    _assert_snapshot_valid(snap_part, "PART_LOAD")
    assert snap_part.state.mode == OperatingMode.PART_LOAD
    assert 2500.0 <= snap_part.state.rpm <= 3400.0
    assert snap_part.state.boost_pressure_hpa > 1350.0
    assert snap_part.state.vehicle_speed_kmh > 40.0
    assert snap_part.can_bus.frames["EGS_0x1AF"].signals["gear"] == 3
    records.append(("PART_LOAD", snap_part))

    # 4. WOT (100% pedal, gear 4 -> 6500 RPM & 1.2 bar boost = 2213 hPa)
    eng.set_gear(4)
    eng.set_mode(OperatingMode.WOT)
    for _ in range(250):
        snap_wot = eng.step(SIM_DT)
    _assert_snapshot_valid(snap_wot, "WOT")
    assert snap_wot.state.mode == OperatingMode.WOT
    assert 6400.0 <= snap_wot.state.rpm <= 6520.0, f"Unexpected WOT RPM: {snap_wot.state.rpm}"
    assert 2190.0 <= snap_wot.state.boost_pressure_hpa <= 2225.0, (
        f"Expected WOT boost ~2213 hPa, got {snap_wot.state.boost_pressure_hpa}"
    )
    assert 19.5 <= snap_wot.state.rail_pressure_mpa <= 20.1
    assert 9.7 <= snap_wot.state.vvt_lift_mm <= 9.95
    assert 0.83 <= snap_wot.state.lambda_actual <= 0.87
    records.append(("WOT", snap_wot))

    # 5. Live 4-byte BE JSON-over-TCP RPC verification on an ephemeral localhost port
    tcp_eng = N20MockEngine()
    tcp_eng.start_loop()
    server = N20TcpServer(DEFAULT_HOST, 0, tcp_eng)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        r_start = tcp_rpc(DEFAULT_HOST, port, {"cmd": "start_engine"})
        assert r_start.get("ok") is True
        r_gear = tcp_rpc(DEFAULT_HOST, port, {"cmd": "set_gear", "gear": 2})
        assert r_gear.get("ok") is True and r_gear.get("gear") == 2
        r_mode = tcp_rpc(DEFAULT_HOST, port, {"cmd": "set_mode", "mode": "IDLE"})
        assert r_mode.get("ok") is True and r_mode.get("mode") == "IDLE"
        r_pedal = tcp_rpc(DEFAULT_HOST, port, {"cmd": "set_pedal", "pedal_pct": 30.0})
        assert r_pedal.get("ok") is True and r_pedal.get("mode") == "PART_LOAD"
        time.sleep(0.08)
        r_snap = tcp_rpc(DEFAULT_HOST, port, {"cmd": "snapshot"})
        assert {"state", "sensors", "actuators", "can_bus"}.issubset(r_snap.keys())
        tcp_snap = N20WaveformSnapshot.from_dict(r_snap)
        _assert_snapshot_valid(tcp_snap, "TCP_RPC")
    finally:
        server.shutdown()
        server.server_close()
        tcp_eng.stop_loop()

    # Print clean summary table
    print("N20B20O0 Phase 1 Mock Engine --self-test PASSED\n")
    hdr = (
        f"{'MODE':<10} {'RPM':>7} {'BOOST':>8} {'MAP':>8} {'RAIL':>6} "
        f"{'VVT':>5} {'LAM':>6} {'TOOTH_us':>9} {'STM_TKS':>8} {'INJ_ms':>7} {'CAN':>4}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, snap in records:
        s = snap.state
        w = snap.sensors
        a = snap.actuators
        print(
            f"{label:<10} {s.rpm:7.1f} {s.boost_pressure_hpa:8.1f} {s.manifold_pressure_hpa:8.1f} "
            f"{s.rail_pressure_mpa:6.2f} {s.vvt_lift_mm:5.2f} {s.lambda_actual:6.3f} "
            f"{w.crank_60_2_tooth_period_us:9.2f} {w.crank_60_2_tooth_period_stm_ticks:8d} "
            f"{a.injector_pw_ms[0]:7.3f} {len(snap.can_bus.frames):4d}"
        )
    print(f"\nTCP JSON-over-TCP (4-byte BE framed) RPC test: OK (tested on {DEFAULT_HOST}:{port})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BMW N20B20O0 Phase 1 50 Hz Mock Engine & TCP Server")
    parser.add_argument("--self-test", action="store_true", help="Run full verification suite and exit")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"TCP bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"TCP bind port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--mode",
        default=OperatingMode.OFF.value,
        choices=[m.value for m in OperatingMode],
        help=f"Initial operating mode (default: {OperatingMode.OFF.value})",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    engine = N20MockEngine()
    if args.mode != OperatingMode.OFF.value:
        engine.set_mode(args.mode)
        for _ in range(150):
            engine.step(SIM_DT)
    engine.start_loop()
    server = N20TcpServer(args.host, args.port, engine)
    print(
        f"N20B20O0 Phase 1 Mock Engine listening on {args.host}:{args.port} "
        f"(50 Hz, 4-byte BE JSON, mode={args.mode})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        engine.stop_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
