# Bimmer Engine — User Guide

## Requirements
- Python 3.10+ (standard library only).

## 1. Running the N20B20O0 Physics Self-Test
Validates the complete `OFF → CRANK → IDLE → PART_LOAD → WOT → IDLE` operating envelope (16 physics assertions):
```bash
python3 n20/engine.py --self-test
```

## 2. Running as a Live TCP/JSON Physics Server
```bash
# Stand-in internal controller (default)
python3 n20/engine.py --serve --host 127.0.0.1 --port 17902 --control-mode standin

# External closed-loop ECU control (ECU pushes actuator commands)
python3 n20/engine.py --serve --host 127.0.0.1 --port 17902 --control-mode firmware
```

## 3. TCP/JSON RPC Protocol
Messages use a 4-byte big-endian unsigned length prefix followed by UTF-8 JSON:

| Command | Payload Example | Description |
|---|---|---|
| `status` | `{"cmd": "status"}` | Returns current operating mode, RPM, MAP, boost, rail, lambda, ECT, oil, battery |
| `snapshot` | `{"cmd": "snapshot"}` | Returns full `N20WaveformSnapshot` (physical state + sensor/actuator waveforms + CAN) |
| `set_mode` | `{"cmd": "set_mode", "mode": "PART_LOAD"}` | Switch operating regime (`OFF`, `IDLE`, `PART_LOAD`, `WOT`, `OVERRUN`) |
| `set_actuators` | `{"cmd": "set_actuators", "vvt_lift_mm": 2.3, ...}` | Drive plant closed-loop from an external ECU in `firmware` mode |
| `set_fault` | `{"cmd": "set_fault", "fault": "boost_leak", "active": true}` | Inject/clear physical engine faults |

## 4. Adding Future Engines (`n55/`, `n63/`, `b48/`)
Clone the `n20/` layout, implement the 5 component modules conforming to `n20/components/INTERFACE.md`, and expose the same TCP/JSON RPC commands so downstream ECUs and diagnostic tools work seamlessly across engine families.
