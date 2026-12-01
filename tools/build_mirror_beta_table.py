# -*- coding: utf-8 -*-
"""从振镜标定表生成“视场坐标 -> 振镜目标角”数据表。

数据来源
--------
workspace 根目录的 ``beta_values_scan_table-v2(2).xlsx``，sheet
``打圈最快顺序_169点(含0轴)``：13×13 = 169 个测点，坐标 x0/y0 取
``±18°`` 步长 3°，每点已算好 ``βx (°)`` / ``βy (°)``（振镜两路目标角）。

模型
----
表中 β 只与到原点的距离 α = hypot(x0, y0) 有关::

    β_total(α) = hypot(βx, βy)          # 只取决于 α
    βx = β_total(α) · x / α
    βy = β_total(α) · y / α

脚本把全部 169 点拟合成 27 个 ``(α, β_total)`` 采样点（α = 0 … 25.4558°），
写成运行时数据表 ``mirror_beta_table.json``；同时保留全部 169 点的原始
βx/βy 供核对。

用法
----
    python tools/build_mirror_beta_table.py
    python tools/build_mirror_beta_table.py --xlsx ../../beta_values_scan_table-v2(2).xlsx \\
        --out mirror_beta_table.json
"""

import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

SHEET = "打圈最快顺序_169点(含0轴)"
FIELD_LIMIT_DEG = 18.0
STEP_DEG = 3.0
TOL = 1e-9


def _find_header(rows):
    """返回 (表头行号, 列号字典)。表头行含有 'βx' 字样。"""
    for i, row in enumerate(rows):
        if any(isinstance(c, str) and "βx" in c for c in row):
            header = row
            break
    else:
        raise ValueError("找不到包含 βx 的表头行")

    col = {}
    for j, c in enumerate(header):
        if not isinstance(c, str):
            continue
        s = c.strip()
        if s.startswith("x0"):
            col["x0"] = j
        elif s.startswith("y0"):
            col["y0"] = j
        elif "βx" in s and "°" in s:
            col["bx"] = j
        elif "βy" in s and "°" in s:
            col["by"] = j
        elif "total" in s:
            col["bt"] = j
    missing = {"x0", "y0", "bx", "by"} - set(col)
    if missing:
        raise ValueError("表头缺列：%s" % ", ".join(sorted(missing)))
    return i, col


def _read_points(xlsx_path):
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    if SHEET not in wb.sheetnames:
        raise ValueError("找不到 sheet %r，现有：%s" % (SHEET, wb.sheetnames))
    ws = wb[SHEET]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    header_i, col = _find_header(rows)

    points = []
    for row in rows[header_i + 1:]:
        x0, y0 = row[col["x0"]], row[col["y0"]]
        bx, by = row[col["bx"]], row[col["by"]]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   for v in (x0, y0, bx, by)):
            continue
        points.append((float(x0), float(y0), float(bx), float(by)))
    return points


def _build_radial(points):
    """把所有测点按 α 归并成 (α, β_total) 采样表，并校验径向模型。"""
    by_alpha = {}
    for x, y, bx, by in points:
        alpha = round(math.hypot(x, y), 9)
        total = math.hypot(bx, by)
        by_alpha.setdefault(alpha, []).append(total)

    for alpha, totals in by_alpha.items():
        if max(totals) - min(totals) > 1e-6:
            raise ValueError("α=%.4f 处的 β_total 不唯一（%r），径向模型不成立"
                             % (alpha, totals))

    alphas = sorted(by_alpha)
    betas = [sum(by_alpha[a]) / len(by_alpha[a]) for a in alphas]
    return alphas, betas


def _check_model(points, alphas, betas):
    """用生成的径向表反算所有测点，误差必须为浮点噪声级。"""
    worst = 0.0
    for x, y, bx, by in points:
        alpha = math.hypot(x, y)
        if alpha == 0.0:
            worst = max(worst, abs(bx), abs(by))
            continue
        total = _interp(alphas, betas, alpha)
        worst = max(worst, abs(total * x / alpha - bx), abs(total * y / alpha - by))
    return worst


def _interp(alphas, betas, alpha):
    if alpha <= alphas[0]:
        return betas[0]
    for i in range(len(alphas) - 1):
        a0, a1 = alphas[i], alphas[i + 1]
        if a0 <= alpha <= a1:
            b0, b1 = betas[i], betas[i + 1]
            return b0 + (b1 - b0) * (alpha - a0) / (a1 - a0)
    return betas[-1]


def build(xlsx_path):
    points = _read_points(xlsx_path)
    if not points:
        raise ValueError("没有读到任何测点")

    xs = sorted({p[0] for p in points})
    ys = sorted({p[1] for p in points})
    expected = int(round((xs[-1] - xs[0]) / STEP_DEG + 1))
    if len(points) != expected * expected:
        raise ValueError("测点不是完整网格：%d 点，期望 %d×%d"
                         % (len(points), expected, expected))

    alphas, betas = _build_radial(points)
    worst = _check_model(points, alphas, betas)
    if worst > 1e-6:
        raise ValueError("径向模型反算误差过大：%.3e" % worst)

    return {
        "meta": {
            "source": os.path.basename(xlsx_path),
            "sheet": SHEET,
            "grid_points": len(points),
            "x_min": xs[0], "x_max": xs[-1],
            "y_min": ys[0], "y_max": ys[-1],
            "step_deg": STEP_DEG,
            "alpha_max_deg": alphas[-1],
            "beta_total_max_deg": betas[-1],
            "model": "beta_total = f(alpha); beta_x = beta_total*x/alpha; "
                     "beta_y = beta_total*y/alpha",
            "fit_max_error_deg": worst,
        },
        "radial": [[a, b] for a, b in zip(alphas, betas)],
        "points": [
            {"x": x, "y": y, "alpha": math.hypot(x, y),
             "beta_x": bx, "beta_y": by, "beta_total": math.hypot(bx, by)}
            for x, y, bx, by in sorted(points)
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="生成振镜目标角数据表 mirror_beta_table.json")
    parser.add_argument("--xlsx", default=os.path.join(
        REPO_ROOT, "..", "beta_values_scan_table-v2(2).xlsx"),
        help="标定表路径（缺省为 workspace 根目录下的 xlsx）")
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "mirror_beta_table.json"),
                        help="输出 JSON 路径")
    args = parser.parse_args(argv)

    xlsx_path = os.path.abspath(args.xlsx)
    if not os.path.exists(xlsx_path):
        parser.error("找不到标定表：%s" % xlsx_path)

    table = build(xlsx_path)
    out_path = os.path.abspath(args.out)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(table, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    meta = table["meta"]
    print("测点 %d 个（%g° ~ %g°，步长 %g°），径向采样 %d 个，α_max=%.4f°，"
          "β_max=%.4f°，拟合误差 %.2e°"
          % (meta["grid_points"], meta["x_min"], meta["x_max"], meta["step_deg"],
             len(table["radial"]), meta["alpha_max_deg"],
             meta["beta_total_max_deg"], meta["fit_max_error_deg"]))
    print("已写入 %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
