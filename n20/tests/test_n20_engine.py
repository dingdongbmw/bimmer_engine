#!/usr/bin/env python3
"""Standalone verification suite for the N20B20O0 500 Hz full-physics engine."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "n20"))

from engine import N20PhysicsEngine  # noqa: E402
from waveform_contract import OperatingMode  # noqa: E402


def main() -> None:
    # 1. Built-in 16-assertion N20 physics self-test
    res = subprocess.run([sys.executable, str(ROOT / "n20/engine.py"), "--self-test"], check=True)
    assert res.returncode == 0

    # 2. Direct Python API check: IDLE -> PART_LOAD -> WOT RPM & boost response
    eng = N20PhysicsEngine(control_mode="standin")
    eng.set_mode(OperatingMode.IDLE)
    for _ in range(1500):
        eng.step(0.002)
    idle_snap = eng.snapshot()
    assert 680.0 <= idle_snap.state.rpm <= 860.0, f"Unexpected idle RPM: {idle_snap.state.rpm}"

    eng.set_mode(OperatingMode.WOT)
    for _ in range(1500):
        eng.step(0.002)
    wot_snap = eng.snapshot()
    assert wot_snap.state.rpm > 2500.0 and wot_snap.state.boost_pressure_hpa > 1500.0, (
        f"Unexpected WOT state: rpm={wot_snap.state.rpm}, boost={wot_snap.state.boost_pressure_hpa}"
    )

    print(
        f"[PASS] N20 Python API verified: IDLE={idle_snap.state.rpm:.1f} rpm -> "
        f"WOT={wot_snap.state.rpm:.1f} rpm, boost={wot_snap.state.boost_pressure_hpa:.1f} hPa"
    )
    print("ALL BIMMER ENGINE N20 TESTS PASSED!")


if __name__ == "__main__":
    main()
