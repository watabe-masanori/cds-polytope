#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Step 1: build a scalar RMS-energy envelope (1-second, non-overlapping
epochs, matching the music-research loudness feature's design) from a
single EEG channel of chb24_01.edf, around its first seizure (onset
480s, per chb24-summary.txt). This is the audio/earthquake-style
scalar sequence + Takens embedding case (safe from the protein
per-frame-vector degeneracy found earlier)."""
import numpy as np
from minimal_edf_reader import EdfFile

f = EdfFile("raw/chb24_01.edf")
print("labels:", f.signal_labels())
CH = "FP1-F7"  # frontal-temporal, common seizure-onset zone
sig = f.get_physical_signal(CH)
fs = f.sample_rate(CH)
print(f"channel={CH} fs={fs}Hz n_samples={len(sig)} duration={len(sig)/fs:.1f}s")

epoch_len = int(round(fs))  # 1-second epochs
n_epochs = len(sig) // epoch_len
epochs = sig[:n_epochs * epoch_len].reshape(n_epochs, epoch_len)
rms = np.sqrt(np.mean(epochs ** 2, axis=1))
print(f"n_epochs={n_epochs} (1s each)")

SEIZURE_ONSET_S = 480
SEIZURE_END_S = 505

np.savez("chb24_01_rms.npz", rms=rms, fs=fs, epoch_len=epoch_len,
         seizure_onset_s=SEIZURE_ONSET_S, seizure_end_s=SEIZURE_END_S)
print("saved chb24_01_rms.npz")
print(f"rms stats: min={rms.min():.2f} median={np.median(rms):.2f} max={rms.max():.2f}")
