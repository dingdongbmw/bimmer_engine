# Bimmer Engine — Architecture & Components

## Repository Layout
Each engine family lives in its own top-level package (`n20/`, with `n55/`, `n63/`, `b48/` following the same contract):

```text
bimmer_engine/
├── docs/
│   ├── architecture.md
│   └── user_guide.md
└── n20/
    ├── engine.py              # 500 Hz integrator + TCP/JSON RPC server
    ├── waveform_contract.py   # Engine state & sensor/actuator/CAN snapshot dataclasses
    ├── waveforms.py           # Electrical sensor, actuator & bus waveform synthesis
    ├── components/
    │   ├── INTERFACE.md       # Standard step(dt, state, inputs) component contract
    │   ├── cranktrain.py      # Slider-crank, inertia J, 60-2 wheel, starter, friction
    │   ├── valvetrain.py      # Dual VANOS phasers + Valvetronic III lift + valve flow
    │   ├── airpath.py         # MAF, TwinScroll compressor/turbine, EWG, CAC, MAP
    │   ├── combustion.py      # HPFP rail, HDEV5 DI, Wiebe p_cyl, knock, cat, LSU 4.9
    │   └── thermal_lube.py    # Coolant/thermostat/EWP, oil pump/cooler, EVAP, battery/IBS
    └── tests/
        └── test_n20_engine.py
```

## Simulation Loop (`500 Hz` / `2 ms` step)
1. **Control Input:** Either the internal `EngineController` (`--control-mode standin`) or an external ECU (`--control-mode firmware` via TCP RPC `set_actuators`) supplies throttle, Valvetronic lift, VANOS intake/exhaust targets, EWG duty, fuel mass/rail target, spark advance, and EWP/fan commands.
2. **Component Integration:** `n20/engine.py` advances all 5 sub-components (`cranktrain`, `valvetrain`, `airpath`, `combustion`, `thermal_lube`) every `2 ms` using the shared `INTERFACE.md` contract.
3. **Waveform Synthesis:** `waveforms.py` derives realistic electrical sensor waveforms (60-2 crank tooth periods, cam edges, MAF/MAP/rail/O2 voltages, NTC resistances, knock amplitude) and PT-CAN/FlexRay bus values into `N20WaveformSnapshot`.
4. **RPC Interface:** Publishes live snapshots and accepts mode/load/fault/actuator commands over 4-byte big-endian length-prefixed JSON over TCP.
