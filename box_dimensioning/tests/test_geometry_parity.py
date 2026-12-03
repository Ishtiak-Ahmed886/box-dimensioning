"""Python-side verification of shared_fixtures/cuboid_parity_fixtures.json against box_geometry.py."""

import json
import os
import numpy as np

from box_dimensioning.dataset.box_geometry import EDGES, compute_volumetric_weight


def test_shared_cuboid_parity_fixtures():
    fixture_path = os.path.join("shared_fixtures", "cuboid_parity_fixtures.json")
    assert os.path.isfile(fixture_path)
    with open(fixture_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Verify 12 edges match 1-indexed EDGES shifted by -1
    expected_edges_0 = [[a - 1, b - 1] for a, b in EDGES]
    assert data["edges_0_indexed"] == expected_edges_0

    for case in data["cases"]:
        verts = np.asarray(case["vertices_m"], dtype=np.float64)
        assert verts.shape == (8, 3)

        # Average 4 parallel edges per axis (same formula as CuboidGeometry.kt)
        ex = np.mean([np.linalg.norm(verts[i] - verts[j]) for i, j in [(0, 4), (1, 5), (2, 6), (3, 7)]]) * 100.0
        ey = np.mean([np.linalg.norm(verts[i] - verts[j]) for i, j in [(0, 2), (4, 6), (1, 3), (5, 7)]]) * 100.0
        ez = np.mean([np.linalg.norm(verts[i] - verts[j]) for i, j in [(0, 1), (2, 3), (4, 5), (6, 7)]]) * 100.0

        l, w, h = sorted([ex, ey, ez], reverse=True)
        assert np.isclose(l, case["expected_length_cm"], atol=1e-4)
        assert np.isclose(w, case["expected_width_cm"], atol=1e-4)
        assert np.isclose(h, case["expected_height_cm"], atol=1e-4)
        assert np.isclose(l * w * h, case["expected_volume_cm3"], atol=1e-2)
        assert np.isclose(compute_volumetric_weight(l, w, h), case["expected_volumetric_weight_kg"], atol=1e-5)
