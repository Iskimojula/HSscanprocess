# -*- coding: utf-8 -*-
"""视场坐标 -> 本征像差查询。

本模块回答“视场坐标 (x, y)（单位：度）处的本征像差是多少”：

* :func:`get_intrinsic_aberration` 返回 15 项 Zernike 系数（单位：µm）；
* :func:`get_intrinsic_sph_cyl_axis` 由其中的 2 阶项换算球镜 / 柱镜 / 轴位
  （sph、cyl 单位屈光度 D，axis 单位度，按论文 2.1.3 的 (2.10)-(2.12)、
  (2.16)-(2.18)，瞳孔半径取入瞳半径 2.00 mm，不含既有代码里的经验系数 0.85）。

数据表
------
``intrinsic_field_aberration.json`` 由 ``tools/build_intrinsic_field_table.py``
从 workspace 根目录 ``res/`` 下的 132 个测量文件生成：±15°、步长 3° 的
11×11 网格，每个网格点取所有有效测量块的均值（块级 max|系数| > 50 µm 剔除）。
121 个网格点中 111 个有效，10 个无效点（8 个待补测点与 (15,-3)、(15,-15)
两个异常点）记录在数据表 ``meta.invalid_points`` 中，查询时由邻近有效点插值。

插值规则
--------
1. 查询点正好落在有效网格点上：直接返回该网格点的数据表值；
2. 查询点所在网格单元四个角点都有效：双线性插值；
3. 四邻域不全：退化为反距离加权——取最近 4 个有效点，权重 1/d²
   （d 为欧氏距离），d = 0 时直接取该点；
4. |x| 或 |y| 超出 15°：先裁剪到 ±15° 边界再查询（不抛异常）。

Zernike 系数顺序与 ``intrinsic_aberration.yaml`` 一致::

    z(0,0),
    z(1,-1), z(1,1),
    z(2,-2), z(2,0), z(2,2),
    z(3,-3), z(3,-1), z(3,1), z(3,3),
    z(4,-4), z(4,-2), z(4,0), z(4,2), z(4,4)

即按 (n, m) 枚举的 Zernike 排列（与 ``optometry.zernike(n, m)`` 的取值一致），
下标 3/4/5 分别为 Z2^-2 / Z2^0 / Z2^2。
"""

import json
import math
import os
from functools import lru_cache

__all__ = [
    "get_intrinsic_aberration",
    "get_intrinsic_sph_cyl_axis",
    "format_report",
    "main",
]

COEF_COUNT = 15

FIELD_X_MIN = -15.0
FIELD_X_MAX = 15.0
FIELD_Y_MIN = -15.0
FIELD_Y_MAX = 15.0
FIELD_STEP = 3.0
GRID_SIZE = 11

_TABLE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "intrinsic_field_aberration.json"
)


@lru_cache(maxsize=1)
def _field_grid():
    """读取并校验数据表。

    返回 ``(valid, entries)``：

    * ``valid``：``(ix, iy) -> 15 项系数元组`` 的字典，只含有效网格点；
    * ``entries``：``(gx, gy, 系数元组)`` 的元组，按网格顺序排列，供反距离加权使用。
    """
    with open(_TABLE_PATH, "r", encoding="utf-8") as fh:
        table = json.load(fh)

    grid = table.get("meta", {}).get("grid", {})
    expected = {
        "x_min": FIELD_X_MIN,
        "x_max": FIELD_X_MAX,
        "y_min": FIELD_Y_MIN,
        "y_max": FIELD_Y_MAX,
        "step": FIELD_STEP,
        "size": GRID_SIZE,
    }
    for key, value in expected.items():
        actual = float(grid.get(key, value))
        if abs(actual - value) > 1e-9:
            raise ValueError(
                "数据表 %s 的 grid.%s=%r 与模块常量 %r 不一致"
                % (_TABLE_PATH, key, actual, value)
            )

    valid = {}
    entries = []
    for point in table["points"]:
        if not point.get("valid"):
            continue
        coef = point.get("coefficients")
        if not coef or len(coef) != COEF_COUNT:
            raise ValueError(
                "数据表 %s 中 (%r, %r) 的系数个数不是 %d"
                % (_TABLE_PATH, point.get("x"), point.get("y"), COEF_COUNT)
            )
        ix = int(round((float(point["x"]) - FIELD_X_MIN) / FIELD_STEP))
        iy = int(round((float(point["y"]) - FIELD_Y_MIN) / FIELD_STEP))
        if not (0 <= ix < GRID_SIZE and 0 <= iy < GRID_SIZE):
            raise ValueError(
                "数据表 %s 中 (%r, %r) 不在 ±15° 网格内"
                % (_TABLE_PATH, point.get("x"), point.get("y"))
            )
        coef = tuple(float(v) for v in coef)
        valid[(ix, iy)] = coef
        gx = FIELD_X_MIN + ix * FIELD_STEP
        gy = FIELD_Y_MIN + iy * FIELD_STEP
        entries.append((gx, gy, coef))

    if not valid:
        raise ValueError("数据表 %s 没有任何有效网格点" % _TABLE_PATH)
    return valid, tuple(entries)


def _clip(x, y):
    """把坐标裁剪到数据表的 ±15° 边界。"""
    x = min(max(x, FIELD_X_MIN), FIELD_X_MAX)
    y = min(max(y, FIELD_Y_MIN), FIELD_Y_MAX)
    return x, y


def _bilinear(x, y, valid):
    """四角都有效时做双线性插值；否则返回 None。"""
    fx = (x - FIELD_X_MIN) / FIELD_STEP
    fy = (y - FIELD_Y_MIN) / FIELD_STEP
    # 右/上边界（fx 或 fy == GRID_SIZE-1）归入最后一个网格单元
    ix = min(max(int(math.floor(fx)), 0), GRID_SIZE - 2)
    iy = min(max(int(math.floor(fy)), 0), GRID_SIZE - 2)
    tx = fx - ix
    ty = fy - iy

    values = []
    for key, weight in (
        ((ix, iy), (1.0 - tx) * (1.0 - ty)),
        ((ix + 1, iy), tx * (1.0 - ty)),
        ((ix, iy + 1), (1.0 - tx) * ty),
        ((ix + 1, iy + 1), tx * ty),
    ):
        coef = valid.get(key)
        if coef is None:  # 四邻域不全，交给反距离加权
            return None
        values.append((coef, weight))
    return [
        math.fsum(coef[k] * weight for coef, weight in values)
        for k in range(COEF_COUNT)
    ]


def _inverse_distance_weighting(x, y, entries):
    """最近 4 个有效点的反距离加权（权重 1/d²，d = 0 时取该点）。"""
    nearest = []
    for gx, gy, coef in entries:
        d2 = (x - gx) ** 2 + (y - gy) ** 2
        nearest.append((d2, gx, gy, coef))
    # (d², gx, gy) 排序保证同一查询结果确定
    nearest.sort(key=lambda item: (item[0], item[1], item[2]))
    nearest = nearest[:4]
    if nearest[0][0] <= 1e-18:
        return list(nearest[0][3])

    weight_sum = 0.0
    acc = [0.0] * COEF_COUNT
    for d2, _gx, _gy, coef in nearest:
        weight = 1.0 / d2
        weight_sum += weight
        for k in range(COEF_COUNT):
            acc[k] += weight * coef[k]
    return [value / weight_sum for value in acc]


def get_intrinsic_aberration(x, y):
    """返回视场坐标 (x, y) 处的 15 项本征像差系数。

    参数
    ----
    x, y : float
        视场坐标，单位：度（与测量文件块头的 坐标X / 坐标Y 一致）。
        超出 ±15° 时自动裁剪到边界；非有限数值抛 ``ValueError``。

    返回
    ----
    list[float]
        15 项 Zernike 系数，单位 µm，顺序为
        z(0,0), z(1,-1), z(1,1), z(2,-2), z(2,0), z(2,2), ...,
        z(4,-4), z(4,-2), z(4,0), z(4,2), z(4,4)。

    插值：有效网格点直接取数据表值；网格单元四角齐全时双线性插值；
    否则用最近 4 个有效点做反距离加权（1/d²）。
    """
    x = float(x)
    y = float(y)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("视场坐标必须是有限数值: (%r, %r)" % (x, y))
    x, y = _clip(x, y)

    valid, entries = _field_grid()

    # 正好落在有效网格点上时直接返回表值，避免浮点插值误差
    fx = (x - FIELD_X_MIN) / FIELD_STEP
    fy = (y - FIELD_Y_MIN) / FIELD_STEP
    ix = int(round(fx))
    iy = int(round(fy))
    if (
        abs(fx - ix) <= 1e-9
        and abs(fy - iy) <= 1e-9
        and 0 <= ix < GRID_SIZE
        and 0 <= iy < GRID_SIZE
    ):
        coef = valid.get((ix, iy))
        if coef is not None:
            return list(coef)

    coef = _bilinear(x, y, valid)
    if coef is None:
        coef = _inverse_distance_weighting(x, y, entries)
    return coef


def get_intrinsic_sph_cyl_axis(x, y, radius=2.0):
    """由 15 项本征像差系数换算球镜 / 柱镜 / 轴位。

    采用论文 2.1.3 节式 (2.10)-(2.12) 与 (2.16)-(2.18)（不加 0.85 系数）::

        M  = -4√3 · Z2^0  / r²
        C+ = -4√6 · Z2^2  / r²
        Cx = -4√6 · Z2^-2 / r²
        sph  = M + √(C+² + Cx²) / 2
        cyl  = -√(C+² + Cx²)
        axis = ½·atan2(Cx, C+)（再按论文规则映射到 0-180°：
               C+ < 0 加 90°；C+ > 0 且 Cx < 0 加 180°）

    参数
    ----
    x, y : float
        视场坐标，单位：度。
    radius : float
        入瞳半径，单位 mm，缺省 2.00 mm（数据块头给定）。

    返回
    ----
    (sph, cyl, axis) : tuple[float, float, float]
        sph / cyl 单位：屈光度 D（系数 µm 除以瞳孔半径 mm 的平方，µm/mm² ≡ m⁻¹）；
        axis 单位度、范围 [0, 180)。r 取入瞳半径（数据块头给定 2.00 mm）。
    """
    radius = float(radius)
    if not (math.isfinite(radius) and radius > 0):
        raise ValueError("入瞳半径必须是正数: %r" % (radius,))

    z = get_intrinsic_aberration(x, y)
    r2 = radius * radius
    m = -4.0 * math.sqrt(3.0) * z[4] / r2
    c_plus = -4.0 * math.sqrt(6.0) * z[5] / r2   # C+，对应 Z2^2
    c_cross = -4.0 * math.sqrt(6.0) * z[3] / r2  # Cx，对应 Z2^-2

    c = math.hypot(c_plus, c_cross)
    sph = m + c / 2.0
    cyl = -c
    axis = 0.5 * math.degrees(math.atan2(c_cross, c_plus))
    if c_plus < 0:
        axis += 90.0
    elif c_plus > 0 and c_cross < 0:
        axis += 180.0
    axis %= 180.0
    return sph, cyl, axis


_ZERNIKE_NAMES = [
    "z(0,0)",
    "z(1,-1)", "z(1,1)",
    "z(2,-2)", "z(2,0)", "z(2,2)",
    "z(3,-3)", "z(3,-1)", "z(3,1)", "z(3,3)",
    "z(4,-4)", "z(4,-2)", "z(4,0)", "z(4,2)", "z(4,4)",
]


def format_report(x, y, radius=2.0):
    """把坐标处的本征像差与 sph/cyl/axis 排成一段可打印文本（CLI 用）。"""
    z = get_intrinsic_aberration(x, y)
    sph, cyl, axis = get_intrinsic_sph_cyl_axis(x, y, radius=radius)
    lines = [
        "视场坐标 (x=%+g deg, y=%+g deg)  r=%.2f mm" % (float(x), float(y), radius),
        "",
    ]
    for name, value in zip(_ZERNIKE_NAMES, z):
        lines.append("  %-9s %+9.4f um" % (name, value))
    lines += [
        "",
        "  sph  %+8.3f D" % sph,
        "  cyl  %+8.3f D" % cyl,
        "  axis %8.1f deg" % axis,
    ]
    return "\n".join(lines)


def main(argv=None):
    """命令行入口：``python intrinsic_field.py 3 6 [--radius 2.0]``。"""
    import argparse

    parser = argparse.ArgumentParser(description="查询视场坐标处的本征像差")
    parser.add_argument("x", type=float, help="视场坐标 x（度）")
    parser.add_argument("y", type=float, help="视场坐标 y（度）")
    parser.add_argument("--radius", type=float, default=2.0,
                        help="入瞳半径，单位 mm（缺省 2.00）")
    args = parser.parse_args(argv)
    print(format_report(args.x, args.y, radius=args.radius))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
