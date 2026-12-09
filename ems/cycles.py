"""Standard driving cycles, rebuilt from their official segment definitions.

NEDC = 4 x ECE-15 (urban) + 1 x EUDC (extra-urban), 1180 s, ~11.0 km.
Each segment is (duration_s, speed_at_end_kmh) and speed is linear inside a segment.
"""
from __future__ import annotations

import numpy as np

# ECE-15 urban cycle, 195 s (UN ECE R83 / 70/220/EEC)
_ECE15 = [
    (11, 0), (4, 15), (8, 15), (2, 10), (3, 0), (21, 0),          # 1st hill
    (5, 15), (2, 15), (5, 32), (24, 32), (8, 10), (3, 0), (21, 0),  # 2nd hill
    (5, 15), (2, 15), (9, 35), (2, 35), (8, 50), (12, 50),          # 3rd hill
    (8, 35), (13, 35), (2, 35), (7, 10), (3, 0), (7, 0),
]

# EUDC extra-urban cycle, 400 s
_EUDC = [
    (20, 0), (5, 15), (2, 15), (9, 35), (2, 35), (8, 50), (2, 50), (13, 70),
    (50, 70), (8, 50), (69, 50), (13, 70), (50, 70), (35, 100), (30, 100),
    (20, 120), (10, 120), (16, 80), (8, 50), (10, 0), (20, 0),
]


def _build(segments, v0=0.0):
    speeds = [v0]
    v = v0
    for dur, v_end in segments:
        speeds.extend(np.linspace(v, v_end, dur + 1)[1:])
        v = v_end
    return np.array(speeds, dtype=float)


def nedc() -> np.ndarray:
    """NEDC speed profile in m/s, sampled at 1 s (1181 samples, t = 0..1180 s)."""
    v = _build(_ECE15)
    for _ in range(3):
        v = np.concatenate([v, _build(_ECE15)[1:]])
    v = np.concatenate([v, _build(_EUDC)[1:]])
    return v / 3.6


def distance_km(v_ms: np.ndarray, dt: float = 1.0) -> float:
    return float(np.trapezoid(v_ms, dx=dt) / 1000.0)
