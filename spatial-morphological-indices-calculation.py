import os
import numpy as np
import pandas as pd
import verde as vd
from scipy import ndimage as ndi
from numpy.linalg import lstsq

# -------------------- 基本参数 --------------------
DAMPING_SPLINE = 0.1
DENSITY = 25
BAND_HALF_WIDTH_CENTER = 1.0
BAND_HALF_WIDTH_EDGE = 0.3
SAFE_MARGIN_OUT = 0.1
SAFE_MARGIN_IN = 0.4
GLOBAL_MAX_BORDER_MARGIN = 1.0
CONNECTIVITY_LARGEST_ISLAND = 2
EPS_EXP_NEG3 = float(np.exp(-3.0))

region = [-3.5, 3.5, -3.7, 3.7]
x_min, x_max, y_min, y_max = region
nx = int(round((x_max - x_min) * DENSITY)) + 1
ny = int(round((y_max - y_min) * DENSITY)) + 1
grid_shape = (ny, nx)

Y_BOTTOM, Y_TOP = y_min, y_max  # -3.7, +3.7

# -------------------- 指标列名配置 --------------------
H_SUFFIXES = [f"h{i}" for i in range(1, 6)]

METRIC_BASE = [
    "PIX", "APV", "LGV", "TGV", "TCV",
    "P_PIX", "P_APV", "P_TGV", "P_TCV"
]

METRIC_DERIVED = [
    "APV_ADJ", "LGV_ADJ", "TGV_ADJ", "TCV_ADJ",
    "TGV/APV", "TCV/APV",
    "P_APV_ADJ", "P_TGV_ADJ", "P_TCV_ADJ",
    "P_TGV/APV", "P_TCV/APV"
]

ALL_METRIC_COLS = [
    f"{m}_{h}" for m in (METRIC_BASE + METRIC_DERIVED) for h in H_SUFFIXES
]

GEOM_COLS = ["center_a", "center_b", "edge_a", "edge_b"]

# 24 通道固定坐标
coordinates = [(-3.3, -2.85), (-2.13, -2.85), (-0.9, -2.85), (0.3, -2.85), (1.5, -2.85), (2.7, -2.85),
               (-2.7, -0.95), (-1.5, -0.95), (-0.3, -0.95), (0.9, -0.95), (2.1, -0.95), (3.3, -0.95),
               (2.7, 0.95), (1.5, 0.95), (0.3, 0.95), (-0.9, 0.95), (-2.1, 0.95), (-3.3, 0.95),
               (3.3, 2.85), (2.1, 2.85), (0.9, 2.85), (-0.3, 2.85), (-1.5, 2.85), (-2.7, 2.85)]
coords_orig = np.array(coordinates, dtype=float)
x_coords_orig, y_coords_orig = coords_orig[:, 0], coords_orig[:, 1]


# -------------------- 工具函数 --------------------
def compute_pca_rotation_to_y(values_5x24, coords_24x2):
    pts_accum = []
    for t in range(values_5x24.shape[0]):
        vals = values_5x24[t]
        mask = vals >= EPS_EXP_NEG3
        if not np.any(mask):
            continue
        v = vals[mask]
        pts = coords_24x2[mask]
        vmax = np.nanmax(v) if np.any(np.isfinite(v)) else 0
        v_norm = v / vmax if vmax > 0 else np.zeros_like(v)
        reps = np.clip(np.round(1 + v_norm * 9).astype(int), 1, 10)
        for p, r in zip(pts, reps):
            pts_accum.append(np.repeat(p[None, :], r, axis=0))
    X = np.vstack(pts_accum) if pts_accum else coords_24x2.copy()
    Xc = X - X.mean(axis=0, keepdims=True)
    C = np.cov(Xc.T)
    eigvals, eigvecs = np.linalg.eigh(C)
    pc1 = eigvecs[:, np.argmax(eigvals)]
    theta_pc1 = np.arctan2(pc1[1], pc1[0])
    angle = (np.pi / 2.0) - theta_pc1
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]], dtype=float)
    return R


def keep_largest_island(f, connectivity=CONNECTIVITY_LARGEST_ISLAND):
    valid = np.isfinite(f)
    if not np.any(valid):
        return f
    structure = ndi.generate_binary_structure(2, connectivity)
    labeled, num = ndi.label(valid, structure=structure)
    if num <= 1:
        return f
    areas = ndi.sum(valid.astype(np.int32), labels=labeled, index=np.arange(1, num + 1))
    target = int(np.argmax(areas)) + 1
    kept = np.full_like(f, np.nan, dtype=float)
    kept[labeled == target] = f[labeled == target]
    return kept


def build_field(values, x_coords, y_coords):
    spline = vd.Spline(damping=DAMPING_SPLINE)
    spline.fit((x_coords, y_coords), values)
    grid = spline.grid(region=region, shape=grid_shape, dims=('y', 'x'))
    f = grid.scalars.values.astype(float)
    x = grid.x.values.astype(float)
    y = grid.y.values.astype(float)
    f = np.clip(f, 0.0, None)
    f = np.where(f < EPS_EXP_NEG3, np.nan, f)
    f = keep_largest_island(f)
    return f, x, y


def compute_grad_and_curvature(f, x, y):
    dx = float(x[1] - x[0]) if len(x) > 1 else 1.0
    dy = float(y[1] - y[0]) if len(y) > 1 else 1.0
    grad_y, grad_x = np.gradient(f, dy, dx)
    _, d2f_dx2 = np.gradient(grad_x, dy, dx)
    return grad_x, grad_y, d2f_dx2


def find_global_max_in_field(f, x, y):
    if f is None or f.size == 0 or np.all(np.isnan(f)):
        return (np.nan, np.nan)
    idx = np.nanargmax(f)
    row, col = np.unravel_index(idx, f.shape)
    return (x[col], y[row])


def is_point_near_border(x0, y0, x, y, margin):
    if np.isnan(x0) or np.isnan(y0):
        return True
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    return (x0 - xmin < margin) or (xmax - x0 < margin) or (y0 - ymin < margin) or (ymax - y0 < margin)


def fit_line_xy(points_xy):
    if points_xy is None or len(points_xy) < 2:
        return (np.nan, np.nan)
    pts = np.asarray(points_xy, dtype=float)
    Y = pts[:, 1]
    A = np.column_stack([Y, np.ones_like(Y)])
    X = pts[:, 0]
    coef, _, _, _ = lstsq(A, X, rcond=None)
    return (coef[0], coef[1])  # a, b for x = a*y + b


def find_near_zero_x_in_band(val_field, x, y, x_center, band_half_width, prefer_mask=None):
    pts = []
    if val_field is None or np.all(np.isnan(val_field)):
        return np.empty((0, 2), dtype=float), (np.nan, np.nan)
    for row in range(val_field.shape[0]):
        mask_band = np.abs(x - x_center) <= band_half_width
        if prefer_mask is not None:
            mask_band = mask_band & prefer_mask[row, :]
        if not np.any(mask_band):
            continue
        row_vals = val_field[row, :]
        candidates = row_vals[mask_band]
        xs = x[mask_band]
        if candidates.size == 0 or np.all(np.isnan(candidates)):
            continue
        abs_vals = np.abs(candidates)
        abs_vals[np.isnan(abs_vals)] = np.inf
        k = int(np.argmin(abs_vals))
        pts.append((xs[k], y[row]))
    if len(pts) < 2:
        return np.array(pts, dtype=float), (np.nan, np.nan)
    return np.array(pts, dtype=float), fit_line_xy(pts)


def split_mask_by_centerline(x, y, line_params):
    a, b = line_params
    if np.isnan(a) or np.isnan(b):
        return (None, 0), (None, 0)
    Xg, Yg = np.meshgrid(x, y)
    Xline = a * Yg + b
    mask_right = Xg > Xline
    mask_left = Xg < Xline
    return (mask_left, int(np.nansum(mask_left))), (mask_right, int(np.nansum(mask_right)))


def build_safe_mask(f, x, y, edge_margin):
    ny, nx = f.shape
    Xg, Yg = np.meshgrid(x, y)
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    edge_mask = (Xg - xmin >= edge_margin) & (xmax - Xg >= edge_margin) & \
                (Yg - ymin >= edge_margin) & (ymax - Yg >= edge_margin)
    valid = np.isfinite(f)
    if not np.any(valid):
        return np.zeros_like(f, dtype=bool)
    dx = float(x[1] - x[0]) if nx > 1 else 1.0
    dy = float(y[1] - y[0]) if ny > 1 else 1.0
    pix = max(min(dx, dy), 1e-12)
    radius = max(int(np.ceil(edge_margin / pix)), 1)
    structure = ndi.iterate_structure(ndi.generate_binary_structure(2, 1), radius)
    inner_valid = ndi.binary_erosion(valid, structure=structure, border_value=0)
    return edge_mask & inner_valid


def mask_pos_on_edge(mask, pos):
    if mask is None or pos is None:
        return True
    r, c = pos
    if r < 0 or r >= mask.shape[0] or c < 0 or c >= mask.shape[1]:
        return True
    if not mask[r, c]:
        return True
    structure = ndi.generate_binary_structure(2, 1)
    eroded = ndi.binary_erosion(mask, structure=structure, border_value=0)
    return not eroded[r, c]


def stage_a_center_check(values, x_coords, y_coords):
    f, x, y = build_field(values, x_coords, y_coords)
    grad_x, _, _ = compute_grad_and_curvature(f, x, y)
    abs_gradx = np.abs(grad_x)

    x_star, y_star = find_global_max_in_field(f, x, y)
    if np.isnan(x_star) or np.isnan(y_star):
        return None
    if is_point_near_border(x_star, y_star, x, y, margin=GLOBAL_MAX_BORDER_MARGIN):
        return None

    _, center_line_params = find_near_zero_x_in_band(abs_gradx, x, y, x_center=x_star,
                                                     band_half_width=BAND_HALF_WIDTH_CENTER)
    if np.isnan(center_line_params[0]) or np.isnan(center_line_params[1]):
        return None

    safe_out = build_safe_mask(f, x, y, SAFE_MARGIN_OUT)
    safe_in = build_safe_mask(f, x, y, SAFE_MARGIN_IN)

    def max_in_mask(arr, mask):
        if mask is None or not np.any(mask):
            return None
        vals = np.where(mask, arr, np.nan)
        if np.all(np.isnan(vals)):
            return None
        idx = np.nanargmax(vals)
        return np.unravel_index(idx, vals.shape)

    pos_out = max_in_mask(abs_gradx, safe_out)
    pos_in = max_in_mask(abs_gradx, safe_in)

    if mask_pos_on_edge(safe_out, pos_out) and mask_pos_on_edge(safe_in, pos_in):
        return None

    return center_line_params


def align_by_center(line_params):
    a, b = line_params
    if np.isnan(a) or np.isnan(b):
        return None
    angle = np.arctan2(a, 1.0)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=float)


def edge_line_in_aligned(values, x_coords, y_coords):
    f, x, y = build_field(values, x_coords, y_coords)
    grad_x, _, d2f_dx2 = compute_grad_and_curvature(f, x, y)
    abs_gradx = np.abs(grad_x)

    x_star, y_star = find_global_max_in_field(f, x, y)
    if np.isnan(x_star) or np.isnan(y_star):
        return (np.nan, np.nan), (np.nan, np.nan)

    _, center_line = find_near_zero_x_in_band(abs_gradx, x, y, x_center=x_star,
                                              band_half_width=BAND_HALF_WIDTH_CENTER)
    if np.isnan(center_line[0]) or np.isnan(center_line[1]):
        return center_line, (np.nan, np.nan)

    (mask_left, area_l), (mask_right, area_r) = split_mask_by_centerline(x, y, center_line)
    valid = np.isfinite(abs_gradx)
    left_valid = mask_left & valid if mask_left is not None else None
    right_valid = mask_right & valid if mask_right is not None else None
    area_l = int(np.nansum(left_valid)) if left_valid is not None else 0
    area_r = int(np.nansum(right_valid)) if right_valid is not None else 0
    chosen_mask = right_valid if area_r >= area_l and area_r > 0 else (left_valid if area_l > 0 else None)

    gmax_xy = None
    if chosen_mask is not None and np.any(chosen_mask):
        masked = np.where(chosen_mask, abs_gradx, np.nan)
        if not np.all(np.isnan(masked)):
            idx = np.nanargmax(masked)
            r, c = np.unravel_index(idx, masked.shape)
            gmax_xy = (x[c], y[r])

    edge_line = (np.nan, np.nan)
    if gmax_xy is not None:
        _, edge_line = find_near_zero_x_in_band(np.abs(d2f_dx2), x, y,
                                                x_center=gmax_xy[0],
                                                band_half_width=BAND_HALF_WIDTH_EDGE,
                                                prefer_mask=chosen_mask)
    return center_line, edge_line


def pr_from_lines(center_line, edge_line, y_bottom=Y_BOTTOM, y_top=Y_TOP):
    a1, b1 = center_line
    a2, b2 = edge_line
    if np.isnan(a1) or np.isnan(b1) or np.isnan(a2) or np.isnan(b2):
        return np.nan

    def x_on(a, b, y):
        return a * y + b

    d_bot = abs(x_on(a1, b1, y_bottom) - x_on(a2, b2, y_bottom))
    d_top = abs(x_on(a1, b1, y_top) - x_on(a2, b2, y_top))
    return (d_bot + d_top) / 2.0


def build_half_pulse_mask(x, y, center_line, edge_line):
    a1, b1 = center_line
    a2, b2 = edge_line
    if np.isnan(a1) or np.isnan(b1) or np.isnan(a2) or np.isnan(b2):
        return None
    Xg, Yg = np.meshgrid(x, y)
    Xc = a1 * Yg + b1
    Xe = a2 * Yg + b2
    # 半脉条带：逐行 y，x 在两线之间；并限制在 y ∈ [Y_BOTTOM, Y_TOP]
    mask_between = ((Xg - Xc) * (Xe - Xc) >= 0) & (np.abs(Xg - Xc) <= np.abs(Xe - Xc))
    mask_y = (Yg >= Y_BOTTOM) & (Yg <= Y_TOP)
    mask = mask_between & mask_y
    return mask


def avg_with_nan_as_zero(arr, mask=None):
    # 全域平均（或在掩膜内先裁剪再平均），NaN 作为 0，分母是参与平均的像素数
    if mask is not None:
        sub = np.where(mask, arr, np.nan)
        arr0 = np.nan_to_num(sub, nan=0.0)
        count = int(np.sum(mask))
        return float(arr0.sum() / count) if count > 0 else np.nan
    else:
        arr0 = np.nan_to_num(arr, nan=0.0)
        return float(arr0.mean())


def avg_on_mask_nan0(arr, mask):
    # 半脉条带平均：仅以条带像素数为分母；掩膜内 NaN 作为 0；掩膜外不计入分母
    if mask is None:
        return np.nan
    denom = int(np.sum(mask))
    if denom == 0:
        return np.nan
    arr0 = np.nan_to_num(arr, nan=0.0)
    return float(arr0[mask].sum() / denom)


def ratio_valid(arr, mask=None):
    # 有效像素占比：非 NaN 数 / 像素总数
    if mask is None:
        denom = arr.size
        if denom == 0:
            return np.nan
        numer = int(np.sum(np.isfinite(arr)))
        return float(numer / denom)
    else:
        denom = int(np.sum(mask))
        if denom == 0:
            return np.nan
        numer = int(np.sum(np.isfinite(arr) & mask))
        return float(numer / denom)


# -------------------- 主流程 --------------------
match_df = pd.read_excel('example.xlsx', sheet_name='Sheet1')

# 不按评分筛选：只保留有“时间点幅值相对路径”的样本
match_df = match_df.dropna(subset=['时间点幅值相对路径'])

# 将除“时间点幅值相对路径”外的其他列保留并在每个文件聚合到一行（取首个非空）
other_cols = [c for c in match_df.columns if c != '时间点幅值相对路径']

results = []
for file_path, group in match_df.groupby('时间点幅值相对路径'):
    try:
        full_file_path = os.path.join('./', str(file_path))
        df = pd.read_excel(full_file_path, sheet_name='sheet1-sum', header=None)
        # 需要 5×24
        if df.shape != (5, 24):
            row_out = {c: group[c].dropna().iloc[0] if group[c].notna().any() else np.nan
                       for c in other_cols}
            row_out.update({'file': file_path, 'status': 'skip_shape', 'PW': np.nan})
            for k in ALL_METRIC_COLS + GEOM_COLS:
                row_out.setdefault(k, np.nan)
            results.append(row_out)
            continue

        values_5x24 = df.values.astype(float)

        # PCA 旋转（使用 5 个时间点的总体特征）
        R_pca = compute_pca_rotation_to_y(values_5x24, coords_orig)
        coords_rot = coords_orig @ R_pca.T
        x_rot, y_rot = coords_rot[:, 0], coords_rot[:, 1]

        # ---------- Stage A 与对齐：仅基于 h1 ----------
        values_h1 = values_5x24[0]
        center_A = stage_a_center_check(values_h1, x_rot, y_rot)
        if center_A is None:
            row_out = {c: group[c].dropna().iloc[0] if group[c].notna().any() else np.nan
                       for c in other_cols}
            row_out.update({'file': file_path, 'status': 'skip_stageA', 'PW': np.nan})
            for k in ALL_METRIC_COLS + GEOM_COLS:
                row_out.setdefault(k, np.nan)
            results.append(row_out)
            continue

        R_align = align_by_center(center_A)
        if R_align is None:
            row_out = {c: group[c].dropna().iloc[0] if group[c].notna().any() else np.nan
                       for c in other_cols}
            row_out.update({'file': file_path, 'status': 'skip_no_align', 'PW': np.nan})
            for k in ALL_METRIC_COLS + GEOM_COLS:
                row_out.setdefault(k, np.nan)
            results.append(row_out)
            continue

        coords_align = coords_rot @ R_align.T
        x_aln, y_aln = coords_align[:, 0], coords_align[:, 1]

        # ---------- PW 直线与 PW 值：仅基于 h1 ----------
        center_B, edge_B = edge_line_in_aligned(values_h1, x_aln, y_aln)
        PW = pr_from_lines(center_B, edge_B, y_bottom=Y_BOTTOM, y_top=Y_TOP)

        # ---------- h1~h5 循环计算指标 ----------
        PIX_common = np.nan   # h1 计算后用于所有时间点
        P_PIX_common = np.nan
        hmask = None          # 半脉掩膜，仅由 h1 建立

        metric_values = {}
        num_times = values_5x24.shape[0]  # 正常为 5

        for h_idx in range(num_times):
            h = h_idx + 1
            suffix = f"_h{h}"

            values_h = values_5x24[h_idx]

            # 插值场与导数
            f, xg, yg = build_field(values_h, x_aln, y_aln)
            grad_x, grad_y, d2f_dx2 = compute_grad_and_curvature(f, xg, yg)
            abs_gradx = np.abs(grad_x)
            abs_grady = np.abs(grad_y)
            abs_d2x = np.abs(d2f_dx2)

            # 全域基础指标（每个时间点都重算）
            APV = avg_with_nan_as_zero(f)
            LGV = avg_with_nan_as_zero(abs_grady)
            TGV = avg_with_nan_as_zero(abs_gradx)
            TCV = avg_with_nan_as_zero(abs_d2x)

            # h1：建立公共 PIX, 半脉掩膜和 P_PIX；并算 h1 的 H_* 指标
            if h_idx == 0:
                PIX_common = ratio_valid(f)  # 全域有效像素占比（仅 h1 计算）

                # 仅当中心线和边缘线有效时才建立半脉掩膜
                if not (np.isnan(center_B[0]) or np.isnan(center_B[1]) or
                        np.isnan(edge_B[0]) or np.isnan(edge_B[1])):
                    hmask = build_half_pulse_mask(xg, yg, center_B, edge_B)
                    if hmask is not None and np.any(hmask):
                        P_PIX_common = ratio_valid(f, hmask)  # 半脉有效像素占比（仅 h1）

                if hmask is not None and np.any(hmask):
                    P_APV = avg_on_mask_nan0(f, hmask)
                    P_LGV = avg_on_mask_nan0(abs_grady, hmask)
                    P_TGV = avg_on_mask_nan0(abs_gradx, hmask)
                    P_TCV = avg_on_mask_nan0(abs_d2x, hmask)
                else:
                    P_APV = P_LGV = P_TGV = P_TCV = np.nan

            # h2~h5：使用同一 hmask 和 P_PIX_common，只重算 H_*（若掩膜存在）
            else:
                if hmask is not None and np.any(hmask):
                    P_APV = avg_on_mask_nan0(f, hmask)
                    P_LGV = avg_on_mask_nan0(abs_grady, hmask)
                    P_TGV = avg_on_mask_nan0(abs_gradx, hmask)
                    P_TCV = avg_on_mask_nan0(abs_d2x, hmask)
                else:
                    P_APV = P_LGV = P_TGV = P_TCV = np.nan

            # ---------- 派生比值指标（所有时间点通用公式） ----------
            # 分母使用 h1 的 PIX 和 P_PIX_common
            PIX_den = PIX_common
            P_PIX_den = P_PIX_common

            APV_PIX = APV / PIX_den if PIX_den > 0 else np.nan
            LGV_PIX = LGV / PIX_den if PIX_den > 0 else np.nan
            TGV_PIX = TGV / PIX_den if PIX_den > 0 else np.nan
            TCV_PIX = TCV / PIX_den if PIX_den > 0 else np.nan

            LGV_APV = LGV / APV if APV > 0 else np.nan
            TGV_APV = TGV / APV if APV > 0 else np.nan
            TCV_APV = TCV / APV if APV > 0 else np.nan

            P_APV_PIX = P_APV / P_PIX_den if P_PIX_den > 0 else np.nan
            P_LGV_PIX = P_LGV / P_PIX_den if P_PIX_den > 0 else np.nan
            P_TGV_PIX = P_TGV / P_PIX_den if P_PIX_den > 0 else np.nan
            P_TCV_PIX = P_TCV / P_PIX_den if P_PIX_den > 0 else np.nan

            P_LGV_APV = P_LGV / P_APV if P_APV > 0 else np.nan
            P_TGV_APV = P_TGV / P_APV if P_APV > 0 else np.nan
            P_TCV_APV = P_TCV / P_APV if P_APV > 0 else np.nan

            # ---------- 写入本时间点所有指标（名称 + _h* 后缀） ----------
            # 基础量：PIX、P_PIX 在每个 h* 列里都沿用 h1 结果，不重复计算
            metric_values[f"PIX{suffix}"] = PIX_common
            metric_values[f"APV{suffix}"] = APV
            metric_values[f"TGV{suffix}"] = TGV
            metric_values[f"TCV{suffix}"] = TCV
            metric_values[f"P_APV{suffix}"] = P_APV
            metric_values[f"P_TGV{suffix}"] = P_TGV
            metric_values[f"P_TCV{suffix}"] = P_TCV

            # 比值量
            metric_values[f"APV_ADJ{suffix}"] = APV_PIX
            metric_values[f"TGV_ADJ{suffix}"] = TGV_PIX
            metric_values[f"TCV_ADJ{suffix}"] = TCV_PIX
            metric_values[f"TGV/APV{suffix}"] = TGV_APV
            metric_values[f"TCV/APV{suffix}"] = TCV_APV
            metric_values[f"P_APV_ADJ{suffix}"] = P_APV_PIX
            metric_values[f"P_TGV_ADJ{suffix}"] = P_TGV_PIX
            metric_values[f"P_TCV_ADJ{suffix}"] = P_TCV_PIX
            metric_values[f"P_TGV/APV{suffix}"] = P_TGV_APV
            metric_values[f"P_TCV/APV{suffix}"] = P_TCV_APV

        # ---------- 汇总输出（携带原表其他列） ----------
        status = 'ok' if np.isfinite(PW) else 'no_edge'
        row_out = {c: group[c].dropna().iloc[0] if group[c].notna().any() else np.nan
                   for c in other_cols}
        row_out.update({
            'file': file_path,
            'status': status,
            'PW': PW,
            'center_a': center_B[0],
            'center_b': center_B[1],
            'edge_a': edge_B[0],
            'edge_b': edge_B[1],
        })
        row_out.update(metric_values)
        results.append(row_out)

    except Exception as e:
        row_out = {c: group[c].dropna().iloc[0] if group[c].notna().any() else np.nan
                   for c in other_cols}
        row_out.update({'file': file_path, 'status': f'error:{e}', 'PW': np.nan})
        for k in ALL_METRIC_COLS + GEOM_COLS:
            row_out.setdefault(k, np.nan)
        results.append(row_out)

# 输出 CSV 到相对路径 ./output
results_df = pd.DataFrame(results)
out_path = os.path.join('PW_results.csv')
results_df.to_csv(out_path, index=False, encoding='utf-8-sig')
print(f'计算完成。结果已保存：{out_path}')