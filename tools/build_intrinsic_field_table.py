# -*- coding: utf-8 -*-
"""从 res/ 原始测量数据生成全视场本征像差数据表。

数据来源
--------
workspace 根目录 ``res/`` 下的 20 个子文件夹（``1`` ~ ``19`` 为同心圆环测点，
``20(坐标轴上点)`` 为坐标轴测点），共 132 个 UTF-8 测量文件（文件无扩展名，
文件名形如 ``2026-11-29 14-36-51``）。每个文件含 10 个测量块，块头的
``坐标X`` / ``坐标Y`` 为该测点的视场坐标（单位：度），``入瞳半径`` 为 2.00 mm；
每块的 ``a_data`` 行为 15 项 Zernike 系数（单位：µm）。

处理规则
--------
1. 坐标四舍五入对齐到 3° 网格（本数据集坐标本身即为 3° 的整数倍）；
2. 单块 ``max|系数| > 50 µm`` 视为测量异常块，整块剔除；
3. 同一坐标汇总所有文件的有效块后取均值；没有有效块则标记为无效点；
4. 输出 ±15°、步长 3° 的 11×11 = 121 个网格点。

用法
----
    python tools/build_intrinsic_field_table.py
    python tools/build_intrinsic_field_table.py --res ../../res --out intrinsic_field_aberration.json

``--res`` 缺省为相对脚本位置的 ``../../res``（即 workspace 根目录下的 res/），
``--out`` 缺省为仓库根目录下的 ``intrinsic_field_aberration.json``。
"""

import argparse
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

# 设计范围：±15°，步长 3°，11×11 网格
X_MIN, X_MAX = -15.0, 15.0
Y_MIN, Y_MAX = -15.0, 15.0
STEP = 3.0
GRID_SIZE = 11

GARBAGE_UM = 50.0          # 块级垃圾判据：max|系数| > 50 µm
PUPIL_RADIUS_MM = 2.0      # 数据块头给出的入瞳半径
COEF_COUNT = 15

ZERNIKE_TERMS = [
    "z(0,0)",
    "z(1,-1)", "z(1,1)",
    "z(2,-2)", "z(2,0)", "z(2,2)",
    "z(3,-3)", "z(3,-1)", "z(3,1)", "z(3,3)",
    "z(4,-4)", "z(4,-2)", "z(4,0)", "z(4,2)", "z(4,4)",
]

NUM = r"[-+]?\d+(?:\.\d+)?"
HEADER_RE = re.compile(r"坐标X[：:]\s*(" + NUM + r").*?坐标Y[：:]\s*(" + NUM + ")")
RADIUS_RE = re.compile(r"入瞳半径[：:]\s*(" + NUM + ")")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def parse_measurement(path):
    """解析一个测量文件，返回 (x, y, 入瞳半径, 测量块列表)。

    每个测量块是 dict，键为 ``ori_a_data`` / ``a_data`` / ``b_data``，
    值是对应的 float 列表。部分文件的 ``b_data`` 后没有冒号，这里一并兼容。
    """
    text = open(path, "rb").read().decode("utf-8", "replace")

    m = HEADER_RE.search(text)
    if m is None:
        raise ValueError("找不到 坐标X/坐标Y 块头")
    x, y = float(m.group(1)), float(m.group(2))

    rm = RADIUS_RE.search(text)
    radius = float(rm.group(1)) if rm else PUPIL_RADIUS_MM

    blocks = []
    cur = {}
    for line in text.splitlines():
        s = line.strip()
        key = None
        for k in ("ori_a_data", "a_data", "b_data"):
            if s.startswith(k):
                key = k
                break
        if key is None:
            continue
        vals = s.split(":", 1)[1] if ":" in s else s[len(key):]
        cur[key] = [float(v) for v in re.findall(NUM, vals)]
        if key == "b_data" and "a_data" in cur:
            blocks.append(cur)
            cur = {}
    if cur.get("a_data"):
        blocks.append(cur)
    return x, y, radius, blocks


def snap_to_grid(value):
    """把坐标对齐到 3° 网格，返回网格坐标；不落在网格上时返回 None。"""
    snapped = round(value / STEP) * STEP
    if abs(snapped - value) > 1e-6:
        return None
    return float(snapped)


def collect_points(res_dir):
    """解析 res_dir 下所有测量文件，按网格坐标汇总有效系数块。"""
    points = {}
    skipped = []
    n_files = 0
    n_blocks = 0
    n_bad = 0
    radii = set()

    for folder in sorted(os.listdir(res_dir)):
        folder_path = os.path.join(res_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        for name in sorted(os.listdir(folder_path)):
            if name.lower().endswith(IMAGE_EXTS):
                continue
            path = os.path.join(folder_path, name)
            if not os.path.isfile(path):
                continue
            rel = folder + "/" + name
            try:
                x, y, radius, blocks = parse_measurement(path)
            except Exception as exc:  # noqa: BLE001 - 单个坏文件不应中断整表生成
                skipped.append((rel, "解析失败: %s" % exc))
                continue

            gx, gy = snap_to_grid(x), snap_to_grid(y)
            if gx is None or gy is None:
                skipped.append((rel, "坐标 (%.2f, %.2f) 不在 3° 网格上" % (x, y)))
                continue
            if not (X_MIN <= gx <= X_MAX and Y_MIN <= gy <= Y_MAX):
                skipped.append((rel, "坐标 (%.2f, %.2f) 超出 ±15° 设计范围" % (gx, gy)))
                continue

            n_files += 1
            radii.add(radius)
            entry = points.setdefault(
                (gx, gy),
                {"coef_blocks": [], "sources": [], "n_blocks": 0, "n_bad": 0},
            )
            entry["sources"].append(rel)
            entry["n_blocks"] += len(blocks)
            n_blocks += len(blocks)

            for block in blocks:
                coef = block.get("a_data")
                if not coef or len(coef) < COEF_COUNT:
                    entry["n_bad"] += 1
                    n_bad += 1
                    continue
                coef = [float(v) for v in coef[:COEF_COUNT]]
                if max(abs(v) for v in coef) > GARBAGE_UM:
                    entry["n_bad"] += 1
                    n_bad += 1
                    continue
                entry["coef_blocks"].append(coef)

    stats = {
        "n_files": n_files,
        "n_blocks": n_blocks,
        "n_bad": n_bad,
        "radii": sorted(radii),
        "skipped": skipped,
    }
    return points, stats


def mean_coefficients(blocks):
    """对若干 15 项系数块逐项求均值（使用 fsum 减少累加误差）。"""
    n = len(blocks)
    means = []
    for k in range(COEF_COUNT):
        value = round(math.fsum(block[k] for block in blocks) / n, 6)
        means.append(0.0 if value == 0 else value)  # 归一化 -0.0
    return means


def build_table(points, stats):
    """生成完整 121 点数据表。"""
    rows = []
    invalid = []
    for ix in range(GRID_SIZE):
        x = round(X_MIN + ix * STEP, 10)
        for iy in range(GRID_SIZE):
            y = round(Y_MIN + iy * STEP, 10)
            entry = points.get((x, y))
            row = {"x": x, "y": y}
            if entry is None:
                row.update(valid=False, reason="missing_data", coefficients=None,
                           n_blocks=0, n_good_blocks=0, sources=[])
                invalid.append((x, y, "missing_data"))
            elif not entry["coef_blocks"]:
                row.update(valid=False, reason="all_blocks_rejected", coefficients=None,
                           n_blocks=entry["n_blocks"], n_good_blocks=0,
                           sources=sorted(entry["sources"]))
                invalid.append((x, y, "all_blocks_rejected"))
            else:
                row.update(valid=True, reason=None,
                           coefficients=mean_coefficients(entry["coef_blocks"]),
                           n_blocks=entry["n_blocks"],
                           n_good_blocks=len(entry["coef_blocks"]),
                           sources=sorted(entry["sources"]))
            rows.append(row)

    radii = stats["radii"]
    meta = {
        "schema_version": 1,
        "description": "扫描式波前像差地形图测量系统 ±15° 全视场本征像差数据表",
        "coordinate_unit": "degree",
        "coefficient_unit": "um",
        "zernike_terms": ZERNIKE_TERMS,
        "grid": {
            "x_min": X_MIN,
            "x_max": X_MAX,
            "y_min": Y_MIN,
            "y_max": Y_MAX,
            "step": STEP,
            "size": GRID_SIZE,
            "point_count": GRID_SIZE * GRID_SIZE,
        },
        "pupil_radius_mm": radii[0] if len(radii) == 1 else PUPIL_RADIUS_MM,
        "garbage_threshold_um": GARBAGE_UM,
        "valid_points": sum(1 for r in rows if r["valid"]),
        "invalid_points": [
            {"x": x, "y": y, "reason": reason} for x, y, reason in invalid
        ],
        "source_note": "数据来自本仓库上一级目录（workspace 根目录）的 res/，按块均值生成",
        "source_files": stats["n_files"],
        "source_blocks": stats["n_blocks"],
        "rejected_blocks": stats["n_bad"],
        "generated_by": "tools/build_intrinsic_field_table.py",
    }
    return {"meta": meta, "points": rows}


def parse_args():
    parser = argparse.ArgumentParser(description="生成 ±15° 本征像差数据表")
    parser.add_argument(
        "--res",
        default=os.path.normpath(os.path.join(HERE, "..", "..", "res")),
        help="原始测量数据目录（缺省：相对脚本位置的 ../../res）",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(REPO_ROOT, "intrinsic_field_aberration.json"),
        help="输出 JSON 路径（缺省：仓库根目录 intrinsic_field_aberration.json）",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    res_dir = os.path.abspath(args.res)
    out_path = os.path.abspath(args.out)
    if not os.path.isdir(res_dir):
        raise SystemExit("测量数据目录不存在: %s" % res_dir)

    print("[build_intrinsic_field_table] res = %s" % res_dir)
    points, stats = collect_points(res_dir)
    table = build_table(points, stats)
    meta = table["meta"]

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(table, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(
        "[build_intrinsic_field_table] 解析 %d 个文件 / %d 个测量块，剔除 %d 个异常块"
        % (stats["n_files"], stats["n_blocks"], stats["n_bad"])
    )
    print(
        "[build_intrinsic_field_table] 入瞳半径 %s mm，有效点 %d / %d"
        % (meta["pupil_radius_mm"], meta["valid_points"], meta["grid"]["point_count"])
    )
    if meta["invalid_points"]:
        print("[build_intrinsic_field_table] 无效点：")
        for item in meta["invalid_points"]:
            print("    (%6.1f, %6.1f)  %s" % (item["x"], item["y"], item["reason"]))
    for rel, reason in stats["skipped"]:
        print("[build_intrinsic_field_table] 跳过 %s：%s" % (rel, reason))
    print("[build_intrinsic_field_table] 写出 -> %s" % out_path)


if __name__ == "__main__":
    main()
