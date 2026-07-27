#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 1: parse the Kumamoto regional pre-mainshock catalog subset
(lon 130.3-131.3, lat 32.2-33.2, 1998-01-01 to 2016-04-16, i.e. up to
but excluding the 01:25 M7.3 mainshock) and build the scalar sequences
PL-27/28 were originally designed for: inter-event time (seconds) and
magnitude, indexed by EVENT COUNT (not wall-clock time) -- the natural
"clock" for a point-process catalog, consistent with the framework's
original earthquake-catalog design (Attractor Zoo / PL-16 era)."""
import numpy as np
from datetime import datetime

rows = []
with open("kumamoto_region_precatalog.csv") as f:
    for line in f:
        dt, lon, lat, dep, mag = line.strip().split(",")
        rows.append((dt, float(lon), float(lat), float(dep), float(mag)))

rows.sort(key=lambda r: r[0])
times = [datetime.strptime(r[0], "%Y-%m-%d %H:%M:%S") for r in rows]
mags = np.array([r[4] for r in rows])
deps = np.array([r[3] for r in rows])

inter_event_sec = np.array([(times[i+1] - times[i]).total_seconds()
                             for i in range(len(times) - 1)])

print(f"n_events={len(rows)}  n_intervals={len(inter_event_sec)}")
print(f"first={times[0]}  last(pre-mainshock)={times[-1]}")
print(f"inter_event_sec: min={inter_event_sec.min():.1f} "
      f"median={np.median(inter_event_sec):.1f} max={inter_event_sec.max():.1f}")
print(f"mag: min={mags.min()} max={mags.max()} mean={mags.mean():.2f}")

np.savez("kumamoto_sequences.npz", inter_event_sec=inter_event_sec,
         mag=mags, dep=deps)
print("saved kumamoto_sequences.npz")
