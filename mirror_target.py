# -*- coding: utf-8 -*-
"""视场坐标 / 扇形扫描坐标 (THETA, ALPHA) -> 振镜目标角（SETX / SETY）。

本模块回答“把光斑打到视场坐标 (x, y)（单位：度）时，振镜两路目标角该给多少”：

* :func:`get_beta_angles` 返回标定表里的 βx / βy（单位：度）；
* :func:`get_mirror_target` 返回界面上的 SETX / SETY（单位：度），映射关系
  与振镜底层 90° 轴旋转标定一致::

      SETX = -βy
      SETY = +βx

扇形扫描用极坐标 (THETA, ALPHA) 记视场点（与论文 3.2.2 的扇形扫描、
workspace 里「同心圆布局转动.docx」的表一致）::

    THETA：方位角（度），0° 指视场 x 轴正方向，逆时针为正
    ALPHA：半径（度），可为负（等价于 THETA+180° 的 |ALPHA|）
    x = ALPHA·cos(THETA)
    y = ALPHA·sin(THETA)

再按径向模型换算::

    β_total(α) 只取决于 α = hypot(x, y) = |ALPHA|
    βx = β_total(α)·cos(THETA)·sign(ALPHA)
    βy = β_total(α)·sin(THETA)·sign(ALPHA)

:func:`get_beta_angles_polar` / :func:`get_mirror_target_polar` 是极坐标版；
它们在「同心圆布局转动.docx」的 25×13 个格子上与表内数值完全一致（四舍五入到
0.01°）。

数据表
------
``mirror_beta_table.json`` 由 ``tools/build_mirror_beta_table.py`` 从 workspace
根目录的 ``beta_values_scan_table-v2(2).xlsx``（sheet ``打圈最快顺序_169点(含0轴)``）
生成：±18°、步长 3° 的 13×13 = 169 个测点，表中每点已算好 βx / βy。

标定表满足径向模型（全部 169 点拟合误差 ~1e-10°）::

    β_total(α) 只取决于 α = hypot(x, y)
    βx = β_total(α) · x / α
    βy = β_total(α) · y / α

因此数据表里存的是 27 个 ``(α, β_total)`` 采样点；查询时按 α 线性插值
（α 采样间隔 0.3°~0.5°，β_total 在 α 上严格单调），任意坐标都能得到连续值，
在 169 个测点上与标定表完全一致（误差 1e-10° 量级）。

边界
----
标定表的定义域是 |x| ≤ 18°、|y| ≤ 18° 的方形视场；超出时按边界裁剪
（不抛异常），调用方可用 :func:`clip_coordinates` 判断输入是否被裁剪。
非有限数值抛 ``ValueError``。
"""

import bisect
import json
import math
import os
from functools import lru_cache

__all__ = [
    "FIELD_LIMIT_DEG",
    "clip_coordinates",
    "get_beta_angles",
    "get_beta_angles_polar",
    "get_mirror_target",
    "get_mirror_target_polar",
    "theta_alpha_to_field",
]

FIELD_LIMIT_DEG = 18.0

_TABLE_NAME = "mirror_beta_table.json"
_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), _TABLE_NAME)


def _resolve_table_path():
    """数据表路径：优先用模块同目录，打包后回退到 resource_path()。"""
    if os.path.exists(_TABLE_PATH):
        return _TABLE_PATH
    try:
        from utils.resources import resource_path
    except Exception:
        return _TABLE_PATH
    return resource_path(_TABLE_NAME)


@lru_cache(maxsize=1)
def _radial_table():
    with open(_resolve_table_path(), "r", encoding="utf-8") as fh:
        table = json.load(fh)
    radial = table["radial"]
    alphas = [float(p[0]) for p in radial]
    betas = [float(p[1]) for p in radial]
    if len(alphas) < 2 or alphas[0] != 0.0:
        raise ValueError("mirror_beta_table.json 的 radial 表不合法：%r" % (radial[:3],))
    return alphas, betas


def _beta_total(alpha):
    """α（度）-> β_total（度），对 (α, β_total) 采样表做线性插值。"""
    alphas, betas = _radial_table()
    if alpha <= 0.0:
        return 0.0
    if alpha >= alphas[-1]:
        return betas[-1]
    i = bisect.bisect_right(alphas, alpha) - 1
    a0, a1 = alphas[i], alphas[i + 1]
    b0, b1 = betas[i], betas[i + 1]
    return b0 + (b1 - b0) * (alpha - a0) / (a1 - a0)


def clip_coordinates(x, y):
    """把坐标裁剪到标定表定义域 ±18°，返回 ``(x, y, clipped)``。"""
    cx = max(-FIELD_LIMIT_DEG, min(FIELD_LIMIT_DEG, x))
    cy = max(-FIELD_LIMIT_DEG, min(FIELD_LIMIT_DEG, y))
    return cx, cy, (cx != x or cy != y)


def get_beta_angles(x, y):
    """返回视场坐标 (x, y) 处的振镜偏角 ``(βx, βy)``，单位：度。

    参数
    ----
    x, y : float
        视场坐标，单位：度（x 轴、y 轴方向的视场角；界面上的 THETA/ALPHA
        经 :func:`theta_alpha_to_field` 换算后就是它）。
        |x| 或 |y| 超过 18° 时裁剪到边界；非有限数值抛 ``ValueError``。

    返回
    ----
    (beta_x, beta_y) : tuple[float, float]
        振镜两路偏角，单位：度。
    """
    x = float(x)
    y = float(y)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("视场坐标必须是有限数值: (%r, %r)" % (x, y))
    x, y, _ = clip_coordinates(x, y)

    alpha = math.hypot(x, y)
    if alpha == 0.0:
        return 0.0, 0.0
    total = _beta_total(alpha)
    return total * x / alpha, total * y / alpha


def get_mirror_target(x, y):
    """返回视场坐标 (x, y) 对应的振镜目标角 ``(setx, sety)``，单位：度。

    映射关系 ``SETX = -βy``、``SETY = +βx``（与振镜底层 90° 轴旋转标定一致）。
    """
    beta_x, beta_y = get_beta_angles(x, y)
    return -beta_y, beta_x


def theta_alpha_to_field(theta, alpha):
    """扇形扫描坐标 (THETA, ALPHA)（度）-> 视场坐标 (x, y)（度）。

    ``x = ALPHA·cos(THETA)``、``y = ALPHA·sin(THETA)``；ALPHA 为负时自然给出
    反方向（等价于 THETA+180° 的 |ALPHA|）。非有限数值抛 ``ValueError``。
    """
    theta = float(theta)
    alpha = float(alpha)
    if not (math.isfinite(theta) and math.isfinite(alpha)):
        raise ValueError("THETA / ALPHA 必须是有限数值: (%r, %r)" % (theta, alpha))
    rad = math.radians(theta)
    return alpha * math.cos(rad), alpha * math.sin(rad)


def get_beta_angles_polar(theta, alpha):
    """返回 (THETA, ALPHA)（度）处的振镜偏角 ``(βx, βy)``，单位：度。"""
    x, y = theta_alpha_to_field(theta, alpha)
    return get_beta_angles(x, y)


def get_mirror_target_polar(theta, alpha):
    """返回 (THETA, ALPHA)（度）对应的振镜目标角 ``(setx, sety)``，单位：度。

    映射关系同 :func:`get_mirror_target`：``SETX = -βy``、``SETY = +βx``。
    """
    beta_x, beta_y = get_beta_angles_polar(theta, alpha)
    return -beta_y, beta_x
