"""STEP 2 - decide which hours are abnormal and group them into periods.

Two independent signals:
  * model        the LightGBM score from your pipeline (trained on labelled LEAD buildings)
  * statistical  distance from this building's own normal pattern (Step 1), in robust standard deviations (z)
'hybrid' (default) flags an hour if EITHER says so. Why both: on your LEAD results the model's strongest signals are
'reading equals 1' and 'reading stuck', so on a building that has neither, the building's own normal pattern is the
more dependable witness of ordinary waste (after-hours load, raised base load, ...).
"""
from __future__ import annotations

import numpy as np

from .baseline import NormalPattern
from .config import AuditConfig


def runs(mask) -> list:
    """[(start, end_inclusive)] of consecutive True values."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def dilate(mask, k: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if k <= 0 or not m.any():
        return m.copy()
    out = m.copy()
    for s, e in runs(m):
        out[max(0, s - k): e + k + 1] = True
    return out


def stat_flags(nrm: NormalPattern, cfg: AuditConfig) -> np.ndarray:
    """Hours at least z_effective robust deviations from normal, for several hours in a row (or extremely far)."""
    a = np.abs(nrm.z)
    cand = np.isfinite(nrm.z) & (a >= cfg.z_effective)
    out = np.zeros(len(a), bool)
    for s, e in runs(cand):
        if (e - s + 1) >= cfg.stat_min_run_h or np.nanmax(a[s:e + 1]) >= cfg.stat_single_hour_z:
            out[s:e + 1] = True
    return out


def build_periods(flagged: np.ndarray, nrm: NormalPattern, cfg: AuditConfig, max_extend: int = 6) -> list:
    """Merge flagged hours separated by <= merge_gap_h, then extend each period's edges while the hours next to it are
    still clearly off (|z| >= half the detection threshold, same direction). Returns [(i0, i1)] inclusive indices."""
    pos = np.flatnonzero(flagged)
    if pos.size == 0:
        return []
    cut = np.flatnonzero(np.diff(pos) > cfg.merge_gap_h + 1)
    first = np.concatenate(([0], cut + 1))
    last = np.concatenate((cut, [pos.size - 1]))
    spans = [(int(pos[a]), int(pos[b])) for a, b in zip(first, last)]

    z, n = nrm.z, len(nrm.z)
    low = 0.5 * cfg.z_effective
    ext = []
    for i0, i1 in spans:
        seg = z[i0:i1 + 1]
        seg = seg[np.isfinite(seg)]
        sign = np.sign(seg.mean()) if seg.size else 0.0
        k = 0
        while i0 - 1 >= 0 and k < max_extend and np.isfinite(z[i0 - 1]) and np.sign(z[i0 - 1]) == sign and abs(z[i0 - 1]) >= low:
            i0 -= 1
            k += 1
        k = 0
        while i1 + 1 < n and k < max_extend and np.isfinite(z[i1 + 1]) and np.sign(z[i1 + 1]) == sign and abs(z[i1 + 1]) >= low:
            i1 += 1
            k += 1
        ext.append((i0, i1))
    merged = [ext[0]]
    for i0, i1 in ext[1:]:
        if i0 - merged[-1][1] - 1 <= cfg.merge_gap_h:
            merged[-1] = (merged[-1][0], max(merged[-1][1], i1))
        else:
            merged.append((i0, i1))
    return [(a, b) for a, b in merged if int(flagged[a:b + 1].sum()) >= cfg.min_event_h]
