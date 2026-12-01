# -*- coding: utf-8 -*-
"""镜面标定表与 mirror_target 查询模块的测试。

标定表 ``mirror_beta_table.json`` 来自 ``beta_values_scan_table-v2(2).xlsx``：
±18°、步长 3° 的 13×13 = 169 个测点。界面把视场坐标 (x, y) 映射成振镜目标角
``SETX = -βy``、``SETY = +βx``。
"""

import json
import math
import os

import pytest

import mirror_target as mt

TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "mirror_beta_table.json")


@pytest.fixture(scope="module")
def table():
    with open(TABLE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def test_table_covers_full_field_grid(table):
    """标定表是 ±18°、步长 3° 的完整 13×13 网格。"""
    meta = table["meta"]
    assert meta["grid_points"] == 169
    assert (meta["x_min"], meta["x_max"]) == (-18.0, 18.0)
    assert (meta["y_min"], meta["y_max"]) == (-18.0, 18.0)
    assert meta["step_deg"] == 3.0
    assert len(table["points"]) == 169
    assert meta["fit_max_error_deg"] < 1e-6


def test_radial_table_is_monotonic(table):
    """β_total 只与到原点的距离 α 有关，且严格单调增。"""
    alphas = [p[0] for p in table["radial"]]
    betas = [p[1] for p in table["radial"]]
    assert alphas[0] == 0.0 and betas[0] == 0.0
    assert alphas == sorted(alphas)
    assert all(b1 > b0 for b0, b1 in zip(betas, betas[1:]))
    assert math.isclose(betas[-1], 6.54694, abs_tol=1e-4)


def test_all_grid_points_match_calibration_table(table):
    """169 个标定测点上，查询结果必须与表里的 βx/βy 一致。"""
    for point in table["points"]:
        beta_x, beta_y = mt.get_beta_angles(point["x"], point["y"])
        assert math.isclose(beta_x, point["beta_x"], abs_tol=1e-6)
        assert math.isclose(beta_y, point["beta_y"], abs_tol=1e-6)


def test_axis_points_map_to_single_mirror_channel():
    """坐标轴上的点只驱动一路振镜：βx(3,0)=0.73343，βy(0,3)=0.73343。"""
    beta_x, beta_y = mt.get_beta_angles(3.0, 0.0)
    assert math.isclose(beta_x, 0.73343, abs_tol=1e-4)
    assert abs(beta_y) < 1e-9

    beta_x, beta_y = mt.get_beta_angles(0.0, 3.0)
    assert math.isclose(beta_y, 0.73343, abs_tol=1e-4)
    assert abs(beta_x) < 1e-9


def test_mirror_target_swaps_and_negates():
    """SETX = -βy、SETY = +βx：(9,12) -> SETX -2.98358、SETY 2.23768。"""
    setx, sety = mt.get_mirror_target(9.0, 12.0)
    assert math.isclose(setx, -2.98358, abs_tol=1e-4)
    assert math.isclose(sety, 2.23768, abs_tol=1e-4)

    # 对角线上两路等值、符号按象限对称
    setx, sety = mt.get_mirror_target(15.0, 15.0)
    assert math.isclose(setx, -3.79668, abs_tol=1e-4)
    assert math.isclose(sety, 3.79668, abs_tol=1e-4)

    setx, sety = mt.get_mirror_target(-15.0, 15.0)
    assert math.isclose(setx, -3.79668, abs_tol=1e-4)
    assert math.isclose(sety, -3.79668, abs_tol=1e-4)


def test_origin_maps_to_zero():
    """原点不需要偏转。"""
    assert mt.get_mirror_target(0.0, 0.0) == (0.0, 0.0)


def test_between_grid_points_is_interpolated():
    """网格点之间按 α 线性插值：结果夹在相邻格点之间、且保持方向。"""
    beta_x, beta_y = mt.get_beta_angles(1.5, 0.0)
    assert abs(beta_y) < 1e-12
    assert 0.0 < beta_x < 0.73343


def test_out_of_field_is_clipped_to_boundary():
    """|坐标| > 18° 时按边界取值并标记为裁剪，而不是抛异常或外推。"""
    clipped_x, clipped_y, clipped = mt.clip_coordinates(20.0, 0.0)
    assert (clipped_x, clipped_y) == (18.0, 0.0)
    assert clipped is True

    assert mt.get_mirror_target(20.0, 0.0) == mt.get_mirror_target(18.0, 0.0)

    _, _, clipped = mt.clip_coordinates(9.0, 12.0)
    assert clipped is False


@pytest.mark.parametrize("bad", [(float("nan"), 0.0), (0.0, float("inf"))])
def test_non_finite_input_raises(bad):
    """非有限输入不能静默当成 0 处理。"""
    with pytest.raises(ValueError):
        mt.get_beta_angles(*bad)
