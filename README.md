# Bimmer Engine

Standalone real-time 500 Hz physical engine simulator suite for BMW powertrains. Currently ships the **N20B20O0** (2.0L TwinPower Turbo I4) full-physics model in `n20/`, structured for future addition of `n55/`, `n63/`, and `b48/` models.

## Features
- **Zero external runtime dependencies:** Pure Python 3 standard library (`math`, `socket`, `json`, `threading`).
- **5-component modular physics (`n20/components/`):** Cranktrain (60-2 crank, inertia, starter, friction), Valvetrain (Valvetronic III continuous lift + dual VANOS), Airpath (TwinScroll turbo, EWG, intercooler, MAF/MAP), Combustion (HPFP rail, HDEV5 DI, Wiebe heat release, LSU 4.9 lambda, knock/misfire), and Thermal/Lube (coolant/oil thermal network, EWP, map thermostat, oil pump, alternator/IBS).
- **Dual control modes:** Built-in stand-in controller (`standin`) or external closed-loop ECU actuator control (`firmware`) over a 4-byte length-prefixed JSON TCP RPC interface (`127.0.0.1:17902`).

## Quickstart
```bash
# Run N20 physics self-test (OFF -> CRANK -> IDLE -> PART_LOAD -> WOT -> IDLE)
python3 n20/engine.py --self-test

# Run unit & RPC test suite
python3 n20/tests/test_n20_engine.py

# Start live 500 Hz N20 physics server
python3 n20/engine.py --serve --host 127.0.0.1 --port 17902 --control-mode standin
```

## Documentation
- [Architecture & Components](docs/architecture.md)
- [User Guide](docs/user_guide.md)
