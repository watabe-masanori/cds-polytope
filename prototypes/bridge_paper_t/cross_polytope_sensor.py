#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Masanori Watabe and Kurado (Claude Sonnet 5)
"""Generic cross-polytope (orthoplex) Sensor for arbitrary dimension,
generalizing wcm_pl.Cell16Sensor (which is exactly this construction
pinned to dim=4). Needed for the native-multi-axis PL-27 extension:
combining k consecutive protein order-parameter frames (5 axes each)
into one embedded point requires a Sensor of dim=5*k, and no existing
fixed-dim Sensor matches an arbitrary k."""
import numpy as np
from wcm_pl import Sensor, same_sign_vertex_risk


class CrossPolytopeSensor(Sensor):
    """dim-D generalized cross-polytope / orthoplex: 2*dim vertices at
    +-e_i for each axis i. Cell16Sensor is the dim=4 special case."""

    def __init__(self, dim: int):
        self.dim = dim
        self.n_vertices = 2 * dim
        verts = []
        for i in range(dim):
            for s in (1.0, -1.0):
                v = [0.0] * dim
                v[i] = s
                verts.append(v)
        self._verts = np.array(verts)

    def vertices(self) -> np.ndarray:
        return self._verts


if __name__ == "__main__":
    for d in [4, 8, 10, 15, 20]:
        s = CrossPolytopeSensor(d)
        audit = same_sign_vertex_risk(s)
        print(f"dim={d}: {audit}")
