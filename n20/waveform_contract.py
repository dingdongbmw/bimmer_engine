"""Phase 1 <-> Phase 2 (RTX 3080 GPU Physics) N20B20O0 Waveform & Inter-ECU Contract.

Defines the exact strongly-typed dataclasses and JSON serialization contract shared
between the Phase 1 real-time mock engine (`n20_phase1_mock_engine.py`), the TC1797
MEVD17.2.4 peripheral bridge, and the Phase 2 GPU physics engine.

Stdlib only (Python 3.10+).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

CONTRACT_SCHEMA_VERSION = "1.0.0"

# TC1797 & N20B20O0 hardware constants
STM_FREQ_HZ = 90_000_000
CRANK_TEETH_TOTAL = 60
CRANK_TEETH_PRESENT = 58
CRANK_GAP_TEETH = 2
CRANK_DEG_PER_TOOTH = 360.0 / CRANK_TEETH_TOTAL  # 6.0 deg/tooth
CYCLE_DEG = 720.0
ADC_BITS = 12
ADC_MAX_12BIT = (1 << ADC_BITS) - 1  # 4095
ADC_VREF = 5.0
N20_FIRING_ORDER: tuple[int, int, int, int] = (1, 3, 4, 2)
N20_DISPLACEMENT_L = 1.997
N20_CYLINDERS = 4

# Base BMW N20 4-window asymmetric camshaft Hall rotor edges in 0..720 deg crank
# (rising, falling) pairs for 4 windows across one cam revolution (= 720 deg crank).
CAM_INTAKE_BASE_WINDOWS_DEG: tuple[tuple[float, float], ...] = (
    (20.0, 95.0),
    (200.0, 290.0),
    (380.0, 445.0),
    (560.0, 665.0),
)
CAM_EXHAUST_BASE_WINDOWS_DEG: tuple[tuple[float, float], ...] = (
    (35.0, 110.0),
    (215.0, 305.0),
    (395.0, 460.0),
    (575.0, 680.0),
)

# Canonical BMW F30 inter-ECU CAN / FlexRay frame catalog exchanged with DME
INTER_ECU_FRAME_CATALOG: dict[str, tuple[str, str, str, str, int, int]] = {
    # key: (bus, source_ecu, source_addr_hex, frame_id, dlc, cycle_ms)
    "FEM_BODY_0x12F": ("PT-CAN", "FEM_BODY", "0x40", "0x12F", 8, 100),
    "FEM_BODY_0x3A0": ("PT-CAN", "FEM_BODY", "0x40", "0x3A0", 8, 200),
    "FEM_BODY_0x5C0": ("PT-CAN", "FEM_BODY", "0x40", "0x5C0", 8, 500),
    "EGS_0x0B0": ("PT-CAN", "EGS", "0x18", "0x0B0", 8, 10),
    "EGS_0x1AF": ("PT-CAN", "EGS", "0x18", "0x1AF", 8, 20),
    "EGS_0x39A": ("PT-CAN", "EGS", "0x18", "0x39A", 8, 100),
    "EGS_0x3FD": ("PT-CAN", "EGS", "0x18", "0x3FD", 8, 200),
    "DSC_55.3.4": ("FlexRay", "DSC", "0x29", "55.3.4", 8, 20),
    "DSC_46.1.2": ("FlexRay", "DSC", "0x29", "46.1.2", 8, 20),
    "DSC_58.1.4": ("FlexRay", "DSC", "0x29", "58.1.4", 8, 20),
    "EKPM2_0x335": ("PT-CAN2", "EKPM2", "0x17", "0x335", 8, 100),
    "KOMBI_0x330": ("PT-CAN", "KOMBI", "0x60", "0x330", 8, 1000),
    "KOMBI_0x328": ("PT-CAN", "KOMBI", "0x60", "0x328", 8, 1000),
    "ICM_272.4.8": ("FlexRay", "ICM", "0x1C", "272.4.8", 8, 100),
    "ICM_55.0.2": ("FlexRay", "ICM", "0x1C", "55.0.2", 8, 20),
    "IHKA3_0x2F9": ("PT-CAN", "IHKA3", "0x78", "0x2F9", 8, 200),
}


class OperatingMode(str, Enum):
    """N20B20O0 engine operating modes."""

    OFF = "OFF"
    KL15_ON = "KL15_ON"
    CRANKING = "CRANKING"
    IDLE = "IDLE"
    PART_LOAD = "PART_LOAD"
    WOT = "WOT"


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def volts_to_adc12(volts: float, vref: float = ADC_VREF) -> int:
    """Convert an analog sensor voltage (0..vref) into a clamped 12-bit ADC count."""
    ratio = clamp(volts / vref, 0.0, 1.0)
    return int(round(ratio * ADC_MAX_12BIT))


def linear_sensor_to_adc12(
    value: float,
    in_min: float,
    in_max: float,
    v_min: float = 0.5,
    v_max: float = 4.5,
) -> int:
    """Convert a linear ratiometric sensor reading (e.g. Bosch T-MAP / rail) to 12-bit ADC."""
    t = clamp((value - in_min) / (in_max - in_min), 0.0, 1.0)
    return volts_to_adc12(v_min + t * (v_max - v_min))


def ntc_temp_c_to_adc12(
    temp_c: float,
    r25_ohm: float = 2500.0,
    beta_k: float = 3450.0,
    r_pullup_ohm: float = 1000.0,
) -> int:
    """Convert Bosch NTC thermistor temperature (deg C) to 12-bit ADC via pull-up divider."""
    t_k = clamp(temp_c + 273.15, 223.15, 443.15)
    t25_k = 298.15
    r_ntc = r25_ohm * math.exp(beta_k * (1.0 / t_k - 1.0 / t25_k))
    v_out = ADC_VREF * (r_ntc / (r_ntc + r_pullup_ohm))
    return volts_to_adc12(v_out)


@dataclass
class N20EngineState:
    """Physical state of the BMW N20B20O0 engine at a simulation instant."""

    mode: OperatingMode = OperatingMode.OFF
    rpm: float = 0.0
    target_rpm: float = 0.0
    crank_angle_deg: float = 0.0  # 0..720 deg (4-stroke cycle)

    coolant_temp_c: float = 90.0
    oil_temp_c: float = 95.0
    intake_air_temp_c: float = 32.0
    ambient_temp_c: float = 22.0
    ambient_pressure_hpa: float = 1013.25

    boost_pressure_hpa: float = 1013.25  # before throttle (pvd_w)
    manifold_pressure_hpa: float = 1013.25  # after throttle (ps_w)

    rail_pressure_mpa: float = 0.5  # HPFP 5..20 MPa running, ~0.5 MPa feed
    rail_target_mpa: float = 0.5
    lp_fuel_pressure_kpa: float = 0.0  # ~500 kPa when EKPM2 active

    throttle_pct: float = 5.0
    pedal_pct: float = 0.0
    vvt_eccentric_deg: float = 6.0  # Valvetronic eccentric shaft angle (deg)
    vvt_lift_mm: float = 0.35  # 0.3..9.9 mm

    vanos_intake_deg: float = 0.0
    vanos_intake_target_deg: float = 0.0
    vanos_exhaust_deg: float = 0.0
    vanos_exhaust_target_deg: float = 0.0

    lambda_actual: float = 1.0
    lambda_target: float = 1.0
    stft_factor: float = 1.0

    ignition_timing_deg: float = 0.0
    coil_dwell_ms: float = 0.0
    fuel_mass_mg_stroke: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    fuel_flow_kgh: float = 0.0
    maf_kgh: float = 0.0
    rel_load_pct: float = 0.0
    sae_load_pct: float = 0.0

    battery_v: float = 12.4
    kl15: bool = False
    kl50: bool = False

    vehicle_speed_kmh: float = 0.0
    gear: int = 0
    clutch_torque_nm: float = 0.0
    egs_torque_req_nm: float = 0.0
    trans_oil_temp_c: float = 75.0
    knock_v: list[float] = field(default_factory=lambda: [0.02, 0.02, 0.02, 0.02])

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mode"] = self.mode.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> N20EngineState:
        payload = dict(data)
        payload["mode"] = OperatingMode(payload["mode"])
        payload["fuel_mass_mg_stroke"] = [float(x) for x in payload["fuel_mass_mg_stroke"]]
        payload["knock_v"] = [float(x) for x in payload["knock_v"]]
        return cls(**payload)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> N20EngineState:
        return cls.from_dict(json.loads(raw))


@dataclass
class N20SensorWaveforms:
    """Hardware-level sensor waveforms mapping 1-to-1 to TC1797 peripherals."""

    # 60-2 crankshaft trigger wheel (58 teeth + 2-tooth gap, 6 deg/tooth, 90 MHz STM)
    crank_60_2_tooth_period_us: float = 0.0
    crank_60_2_tooth_period_stm_ticks: int = 0
    crank_60_2_gap_period_us: float = 0.0
    crank_60_2_gap_stm_ticks: int = 0
    crank_60_2_tooth_index: int = 0  # 0..57 active tooth, 58..59 missing gap

    # 4-window BMW Hall rotor camshaft edges (0..720 deg crank, shifted by VANOS)
    cam_intake_edges_deg: list[float] = field(default_factory=list)
    cam_exhaust_edges_deg: list[float] = field(default_factory=list)

    # TC1797 ADC0 / ADC1 / ADC2 / FADC exact 12-bit counts (0..4095)
    adc0_raw_12bit: dict[str, int] = field(default_factory=dict)
    adc1_raw_12bit: dict[str, int] = field(default_factory=dict)
    adc2_raw_12bit: dict[str, int] = field(default_factory=dict)
    fadc_knock_12bit: list[int] = field(default_factory=lambda: [0, 0, 0, 0])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> N20SensorWaveforms:
        payload = dict(data)
        payload["cam_intake_edges_deg"] = [float(x) for x in payload["cam_intake_edges_deg"]]
        payload["cam_exhaust_edges_deg"] = [float(x) for x in payload["cam_exhaust_edges_deg"]]
        payload["adc0_raw_12bit"] = {str(k): int(v) for k, v in payload["adc0_raw_12bit"].items()}
        payload["adc1_raw_12bit"] = {str(k): int(v) for k, v in payload["adc1_raw_12bit"].items()}
        payload["adc2_raw_12bit"] = {str(k): int(v) for k, v in payload["adc2_raw_12bit"].items()}
        payload["fadc_knock_12bit"] = [int(x) for x in payload["fadc_knock_12bit"]]
        return cls(**payload)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> N20SensorWaveforms:
        return cls.from_dict(json.loads(raw))


@dataclass
class N20ActuatorWaveforms:
    """Hardware-level actuator outputs expected from TC1797 GPTA0/GPTA1/LTCA2/MSC/BSD."""

    injector_pw_ms: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    firing_order: list[int] = field(default_factory=lambda: list(N20_FIRING_ORDER))
    ignition_dwell_ms: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    spark_angle_btdc_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])

    vanos_in_pwm_pct: float = 0.0
    vanos_ex_pwm_pct: float = 0.0
    vvt_motor_pwm_pct: float = 0.0
    throttle_hbridge_pwm_pct: float = 0.0
    wastegate_pwm_pct: float = 0.0
    hpfp_msv_angle_deg: float = 0.0
    ewp_bsd_rpm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> N20ActuatorWaveforms:
        payload = dict(data)
        payload["injector_pw_ms"] = [float(x) for x in payload["injector_pw_ms"]]
        payload["firing_order"] = [int(x) for x in payload.get("firing_order", N20_FIRING_ORDER)]
        payload["ignition_dwell_ms"] = [float(x) for x in payload["ignition_dwell_ms"]]
        payload["spark_angle_btdc_deg"] = [float(x) for x in payload["spark_angle_btdc_deg"]]
        return cls(**payload)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> N20ActuatorWaveforms:
        return cls.from_dict(json.loads(raw))


@dataclass
class InterEcuCanFrame:
    """Single BMW F30 PT-CAN / PT-CAN2 / FlexRay frame exchanged with DME."""

    bus: str  # "PT-CAN", "PT-CAN2", "FlexRay"
    source_ecu: str  # e.g. "FEM_BODY", "EGS", "DSC", "EKPM2", "KOMBI", "ICM", "IHKA3"
    source_addr_hex: str  # e.g. "0x40", "0x18", "0x29", "0x17", "0x60", "0x1C", "0x78"
    frame_id: str  # e.g. "0x12F" or "55.3.4"
    dlc: int
    data_hex: str  # uppercase hex payload (2 * dlc chars)
    cycle_ms: int
    signals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InterEcuCanFrame:
        payload = dict(data)
        payload["dlc"] = int(payload["dlc"])
        payload["cycle_ms"] = int(payload["cycle_ms"])
        payload["signals"] = dict(payload.get("signals", {}))
        return cls(**payload)


@dataclass
class InterEcuCanBusState:
    """Complete snapshot of BMW F30 inter-ECU CAN / FlexRay traffic seen by DME."""

    alive_counter: int = 0  # 0..14 BMW rolling alive counter
    frames: dict[str, InterEcuCanFrame] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alive_counter": self.alive_counter,
            "frames": {k: v.to_dict() for k, v in self.frames.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InterEcuCanBusState:
        return cls(
            alive_counter=int(data["alive_counter"]),
            frames={
                str(k): InterEcuCanFrame.from_dict(v)
                for k, v in data["frames"].items()
            },
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> InterEcuCanBusState:
        return cls.from_dict(json.loads(raw))


@dataclass
class N20WaveformSnapshot:
    """Full Phase 1 <-> Phase 2 exchange packet."""

    state: N20EngineState
    sensors: N20SensorWaveforms
    actuators: N20ActuatorWaveforms
    can_bus: InterEcuCanBusState
    tick: int = 0
    timestamp_s: float = 0.0
    schema_version: str = CONTRACT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tick": self.tick,
            "timestamp_s": self.timestamp_s,
            "state": self.state.to_dict(),
            "sensors": self.sensors.to_dict(),
            "actuators": self.actuators.to_dict(),
            "can_bus": self.can_bus.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> N20WaveformSnapshot:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_SCHEMA_VERSION)),
            tick=int(data.get("tick", 0)),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            state=N20EngineState.from_dict(data["state"]),
            sensors=N20SensorWaveforms.from_dict(data["sensors"]),
            actuators=N20ActuatorWaveforms.from_dict(data["actuators"]),
            can_bus=InterEcuCanBusState.from_dict(data["can_bus"]),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> N20WaveformSnapshot:
        return cls.from_dict(json.loads(raw))
