"""在完整三维物理域显示流体和固体的有符号温度误差。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


_ERROR_COLORS = LinearSegmentedColormap.from_list(
    "temperature_error",
    ["#17386b", "#397db0", "#d8dcdd", "#dd774e", "#8e2239"],
    N=512,
)


def _domain(edges, region, mask, error):
    """提取完整相域的位置、实际控制体体积与外侧单元标记。"""
    indices = np.where(mask)
    widths = tuple(np.diff(edge) for edge in edges)
    coord = np.column_stack([0.5 * (e[i] + e[i + 1]) for e, i in zip(edges, indices, strict=True)]) * 1000.0
    weights = np.prod([w[i] for w, i in zip(widths, indices, strict=True)], axis=0)
    lower = [e[i.min()] * 1000.0 for e, i in zip(edges, indices, strict=True)]
    upper = [e[i.max() + 1] * 1000.0 for e, i in zip(edges, indices, strict=True)]
    skin = np.zeros(region.shape, dtype=bool)
    for axis in range(3):
        face = np.moveaxis(skin, axis, 0)
        live = np.moveaxis(mask, axis, 0)
        face[1:] |= ~live[:-1]
        face[:-1] |= ~live[1:]
        face[[0, -1]] = True
    return coord, error[mask], weights, skin[mask], np.asarray(lower), np.asarray(upper)


def _sample(errors, cap):
    """超出绘图点数时固定采样次序，并保留最冷和最热误差点。"""
    count = len(errors)
    if count <= cap:
        return np.arange(count)
    rows = np.random.default_rng(42).choice(count, cap - 2, replace=False)
    return np.unique(np.r_[rows, np.argmax(errors), np.argmin(errors)])


def _panel(figure, axis, domain, name, cap):
    """在正交物理坐标内绘制实体体点与以开尔文标注的独立色标。"""
    coord, errors, volume, skin, lower, upper = domain
    shown = _sample(errors, cap)
    rmse = float(np.sqrt(np.average(errors**2, weights=volume)))
    maximum = float(np.max(np.abs(errors)))
    scale = max(maximum, 1.0e-9)
    norm = AsinhNorm(linear_width=max(0.32 * rmse, 0.035 * scale), vmin=-scale, vmax=scale)
    rgba = _ERROR_COLORS(norm(errors[shown]))
    intensity = np.abs(2.0 * norm(errors[shown]) - 1.0)
    if name == "Fluid":
        rgba[:, 3] = 0.12 + 0.72 * intensity
        size = np.clip(12800.0 / len(shown), 2.4, 8.0)
    else:
        rgba[:, 3] = np.where(skin[shown], 0.82, 0.36) + 0.13 * intensity
        size = np.where(skin[shown], 5.1, 3.1)

    axis.set_proj_type("ortho")
    axis.view_init(elev=31, azim=-36, vertical_axis="y")
    span = upper - lower
    pad = np.maximum(0.048 * span, 0.009 * span.max())
    axis.set_box_aspect(span + 2.0 * pad, zoom=1.07)
    axis.set(
        xlim=(lower[0] - pad[0], upper[0] + pad[0]),
        ylim=(lower[1] - pad[1], upper[1] + pad[1]),
        zlim=(lower[2] - pad[2], upper[2] + pad[2]),
        xlabel="x (mm)",
        ylabel="y (mm)",
        zlabel="z (mm)",
    )
    axis.tick_params(labelsize=8, pad=2, colors="#414d5a")
    for a, extent in zip((axis.xaxis, axis.yaxis, axis.zaxis), span, strict=True):
        a.label.set_color("#344456")
        a.set_major_locator(MaxNLocator(2 if extent < 0.2 * span.max() else 4, min_n_ticks=1))
        a.pane.set_edgecolor("#d9e0e5")
        a.pane.set_facecolor("#f4f6f7")
    axis.scatter(*coord[shown].T, c=rgba, s=size, linewidths=0, depthshade=False)
    axis.set_title(name, loc="left", color="#1c3348", fontsize=14, fontweight="bold", pad=15)
    axis.text2D(
        0.0,
        1.005,
        f"RMSE {rmse:.3g} K   |   Max |error| {maximum:.3g} K   |   {len(shown):,} of {len(errors):,} centers",
        transform=axis.transAxes,
        ha="left",
        fontsize=9,
        color="#435467",
    )

    bar = figure.colorbar(
        ScalarMappable(norm=norm, cmap=_ERROR_COLORS),
        ax=axis,
        location="bottom",
        shrink=0.89,
        fraction=0.055,
        pad=0.025,
        aspect=32,
    )
    bar.set_label("Signed temperature error (K) · symmetric asinh scale", fontsize=9, color="#344456")
    bar.ax.tick_params(labelsize=8, color="#748190", labelcolor="#414d5a", length=3.0)
    bar.outline.set_edgecolor("#bcc6ce")
    bar.outline.set_linewidth(0.65)
    ticks = np.asarray((-1.0, -0.30, -0.08, 0.0, 0.08, 0.30, 1.0)) * scale
    bar.set_ticks(ticks, labels=[f"{v:.3g}".replace("-", "−") for v in ticks])


def plot_errors(case, T, T_ref, output):
    """保存真实物理网格中预测减参考的流体和固体三维体点图。"""
    out = Path(output)
    if out.suffix.lower() != ".png":
        raise ValueError("温度误差图需保存为 PNG")
    edges = tuple(np.asarray(case[f"{axis}_edges"], dtype=float) for axis in "xyz")
    if any(
        edge.ndim != 1 or len(edge) < 2 or not np.isfinite(edge).all() or np.any(np.diff(edge) <= 0.0)
        for edge in edges
    ):
        raise ValueError("三条物理网格坐标轴必须有限且严格递增")
    region = np.asarray(case["region"])
    shape = tuple(len(edge) - 1 for edge in edges)
    predicted, reference = np.asarray(T, dtype=float), np.asarray(T_ref, dtype=float)
    if region.shape != shape or predicted.shape != shape or reference.shape != shape:
        raise ValueError("材料编号和预测、参考温度必须在同一三维网格对齐")
    from .caseio import solid_mask

    fluid, solid = region == 0, solid_mask(case)
    if not fluid.any() or not solid.any() or np.any(region < 0):
        raise ValueError("三维流固温差图需同时具有非空流体区域 0 和正编号固体区域")
    error = predicted - reference
    if not np.isfinite(error).all():
        raise ValueError("预测与参考温度必须提供有限的开尔文值")

    figure = Figure(figsize=(12.7, 5.8), layout="constrained", facecolor="#ffffff")
    FigureCanvasAgg(figure)
    figure.get_layout_engine().set(w_pad=0.20, h_pad=0.10)
    case_id = str(case["case_id"])
    figure.suptitle(f"{case_id}    Signed temperature error", color="#162d40", fontsize=18, fontweight="bold")
    for index, (name, mask) in enumerate((("Fluid", fluid), ("Solid", solid)), start=1):
        axis = figure.add_subplot(1, 2, index, projection="3d")
        _panel(figure, axis, _domain(edges, region, mask, error), name, cap=15000)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=185, facecolor=figure.get_facecolor())
    figure.clear()
    return out
