# -*- coding: utf-8 -*-
"""intrinsic_field 的测试：数据表完整性、网格点取值、插值与 sph/cyl/axis 公式。"""

import json
import math
import os
import subprocess
import sys

import pytest

import intrinsic_field

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_PATH = os.path.join(REPO_ROOT, "intrinsic_field_aberration.json")

with open(TABLE_PATH, "r", encoding="utf-8") as _fh:
    TABLE = json.load(_fh)

POINTS = {(float(p["x"]), float(p["y"])): p for p in TABLE["points"]}
VALID_POINTS = {xy: p for xy, p in POINTS.items() if p["valid"]}
INVALID_POINTS = {xy: p for xy, p in POINTS.items() if not p["valid"]}

GRID_AXIS = [float(v) for v in range(-15, 16, 3)]

# 已知的 10 个无效点：8 个待补测点 + (15,-3)、(15,-15) 两个数据异常点
KNOWN_INVALID = {
    (-15.0, -15.0),
    (-12.0, -15.0),
    (-9.0, -15.0),
    (-6.0, -15.0),
    (-3.0, -15.0),
    (3.0, -15.0),
    (6.0, -15.0),
    (15.0, -15.0),
    (15.0, -9.0),
    (15.0, -3.0),
}


def _manual_sph_cyl_axis(z, radius=2.0):
    """独立按论文式 (2.10)-(2.12)、(2.16)-(2.18) 重算，用于对照。"""
    r2 = radius ** 2
    m = -4.0 * math.sqrt(3.0) * z[4] / r2
    c_plus = -4.0 * math.sqrt(6.0) * z[5] / r2
    c_cross = -4.0 * math.sqrt(6.0) * z[3] / r2
    c = math.hypot(c_plus, c_cross)
    sph = m + c / 2.0
    cyl = -c
    axis = 0.5 * math.degrees(math.atan2(c_cross, c_plus))
    if c_plus < 0:
        axis += 90.0
    elif c_plus > 0 and c_cross < 0:
        axis += 180.0
    return sph, cyl, axis % 180.0


def test_table_is_full_grid():
    assert TABLE["meta"]["grid"]["point_count"] == 121
    assert len(TABLE["points"]) == 121
    assert len(POINTS) == 121
    expected = {(x, y) for x in GRID_AXIS for y in GRID_AXIS}
    assert set(POINTS) == expected
    assert len(TABLE["meta"]["zernike_terms"]) == 15
    assert len(VALID_POINTS) == 111


def test_invalid_points_match_known_set():
    assert set(INVALID_POINTS) == KNOWN_INVALID
    for xy, point in INVALID_POINTS.items():
        assert point["valid"] is False, xy
        assert point["coefficients"] is None, xy
        assert point["reason"] in ("missing_data", "all_blocks_rejected"), xy
    # (15, 0) 有有效数据，必须纳入
    assert (15.0, 0.0) in VALID_POINTS


def test_valid_grid_points_return_table_values():
    for xy, point in VALID_POINTS.items():
        got = intrinsic_field.get_intrinsic_aberration(*xy)
        assert got == point["coefficients"], xy


def test_origin_is_available():
    z = intrinsic_field.get_intrinsic_aberration(0.0, 0.0)
    assert len(z) == 15
    assert all(math.isfinite(v) for v in z)
    assert z == POINTS[(0.0, 0.0)]["coefficients"]


def test_out_of_range_is_clipped():
    cases = [
        ((18.0, 18.0), (15.0, 15.0)),
        ((-30.0, 7.0), (-15.0, 7.0)),
        ((3.0, -40.0), (3.0, -15.0)),
        ((-100.0, -100.0), (-15.0, -15.0)),
    ]
    for query, clipped in cases:
        assert intrinsic_field.get_intrinsic_aberration(*query) == (
            intrinsic_field.get_intrinsic_aberration(*clipped)
        ), query


def test_bilinear_center_of_full_cell():
    # (1.5, 1.5) 是网格单元 (0,0)-(3,3) 的中心，双线性插值 = 四角均值
    z = intrinsic_field.get_intrinsic_aberration(1.5, 1.5)
    corners = [POINTS[(0.0, 0.0)], POINTS[(3.0, 0.0)], POINTS[(0.0, 3.0)], POINTS[(3.0, 3.0)]]
    assert all(c["valid"] for c in corners)
    for k in range(15):
        expected = sum(c["coefficients"][k] for c in corners) / 4.0
        assert z[k] == pytest.approx(expected, abs=1e-12)


def test_invalid_points_interpolate_finite():
    for xy in INVALID_POINTS:
        z = intrinsic_field.get_intrinsic_aberration(*xy)
        assert len(z) == 15, xy
        assert all(math.isfinite(v) for v in z), xy


def test_sph_cyl_axis_matches_formula():
    sample_points = [(-15.0, -15.0), (15.0, -3.0), (-9.0, 6.0), (1.5, 2.5), (0.0, 0.0), (15.0, 0.0)]
    for xy in sample_points:
        z = intrinsic_field.get_intrinsic_aberration(*xy)
        expected = _manual_sph_cyl_axis(z)
        got = intrinsic_field.get_intrinsic_sph_cyl_axis(*xy)
        assert got[0] == pytest.approx(expected[0], abs=1e-6), xy
        assert got[1] == pytest.approx(expected[1], abs=1e-6), xy
        assert got[2] == pytest.approx(expected[2], abs=1e-6), xy
        assert 0.0 <= got[2] < 180.0, xy


def test_sph_cyl_axis_radius_scaling():
    sph2, cyl2, axis2 = intrinsic_field.get_intrinsic_sph_cyl_axis(0.0, 0.0, radius=2.0)
    sph1, cyl1, axis1 = intrinsic_field.get_intrinsic_sph_cyl_axis(0.0, 0.0, radius=1.0)
    assert sph1 == pytest.approx(4.0 * sph2, abs=1e-9)
    assert cyl1 == pytest.approx(4.0 * cyl2, abs=1e-9)
    assert axis1 == pytest.approx(axis2, abs=1e-9)


def test_non_finite_coordinate_raises():
    with pytest.raises(ValueError):
        intrinsic_field.get_intrinsic_aberration(float("nan"), 0.0)
    with pytest.raises(ValueError):
        intrinsic_field.get_intrinsic_sph_cyl_axis(0.0, float("inf"))
    with pytest.raises(ValueError):
        intrinsic_field.get_intrinsic_sph_cyl_axis(0.0, 0.0, radius=0.0)


def test_format_report_contains_coefficients_and_refraction():
    text = intrinsic_field.format_report(3.0, 6.0)
    assert "z(2,0)" in text and "z(4,4)" in text
    sph, cyl, axis = intrinsic_field.get_intrinsic_sph_cyl_axis(3.0, 6.0)
    assert ("%+8.3f D" % sph) in text
    assert ("%+8.3f D" % cyl) in text
    assert ("%8.1f deg" % axis) in text


def test_cli_entry_point_runs():
    """``python intrinsic_field.py 3 6`` 应打印系数与 sph/cyl/axis。"""
    result = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "intrinsic_field.py"), "3", "6"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    out = result.stdout.decode("utf-8", "replace")
    assert "sph" in out and "cyl" in out and "axis" in out
