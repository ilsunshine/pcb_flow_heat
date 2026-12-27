"""非均匀正交网格上的稳态热控制体算子。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PhysicalCase:
    """共形网格、材料与固定 MAC 面速度的纯物理训练输入。"""

    edges: tuple[np.ndarray, np.ndarray, np.ndarray]
    regions: np.ndarray
    conductivity: np.ndarray
    source: np.ndarray
    velocity: tuple[np.ndarray, np.ndarray, np.ndarray]
    metadata: dict
    open_cut_boundaries: bool = False

    @property
    def capacity(self):
        """返回流体体积热容 J/(m³ K)。"""
        return self.metadata["density_kg_m3"] * self.metadata["specific_heat_J_kgK"]

    @property
    def inlet(self):
        """返回均匀入口温度和显焓基准。"""
        return self.metadata["inlet_temperature_K"]

    def cell_bounds(self, indices):
        """按单元序号返回物理上下角点。"""
        return np.stack(
            [np.column_stack([self.edges[i][indices[:, i] + d] for i in range(3)]) for d in (0, 1)], axis=1
        )


def aligned_mac(regions, velocity):
    """核对 x、y、z 三组 MAC 面按正轴定向的速度形状和有限值。"""
    values = tuple(np.asarray(u) for u in velocity)
    if len(values) != 3:
        raise ValueError("MAC 速度须含 x、y、z 三组面")
    for axis, u in enumerate(values):
        if u.shape != tuple(n + (axis == d) for d, n in enumerate(regions.shape)):
            raise ValueError("MAC 面速度和网格不对齐")
        if u.dtype.kind not in "fiu" or not np.isfinite(u).all():
            raise ValueError("MAC 面速度必须为有限的实数")
    return values


@dataclass(frozen=True)
class PhysicsOperator:
    """矩阵作用于单元中心温升，行残差及输入源项均为 W。"""

    case: PhysicalCase
    matrix: object
    source: np.ndarray
    centers: np.ndarray
    volume: np.ndarray
    inlet_conductance: np.ndarray
    inlet_outflow_capacity: np.ndarray
    outlet_capacity: np.ndarray
    advection: str
    cut_outflow_capacity: dict = field(default_factory=dict)

    @property
    def exhaust_capacity(self):
        """温标使用开口排出的总热容流率。"""
        capacity = float(self.outlet_capacity.sum())
        if self.case.open_cut_boundaries:
            capacity += float(self.inlet_outflow_capacity.sum())
            capacity += sum(float(coefficient.sum()) for coefficient in self.cut_outflow_capacity.values())
        return capacity

    def power_audit(self, rise):
        """用同一保守面算子计算全域与逐区净外向功率。"""
        rise = np.asarray(rise).reshape(self.case.regions.shape)
        residual = self.matrix @ rise.ravel() - self.source
        labels = self.case.regions.ravel()
        count = len(self.case.conductivity)
        source = np.bincount(labels, weights=self.source, minlength=count)
        defect = np.bincount(labels, weights=residual, minlength=count)
        inlet = float(np.sum(rise[0] * self.inlet_conductance))
        inlet_outflow = float(np.sum(rise[0] * self.inlet_outflow_capacity))
        outlet = float(np.sum(rise[-1] * self.outlet_capacity))
        exterior = inlet + outlet + inlet_outflow
        cuts = {}
        for axis, key in enumerate("yz", start=1):
            for name, end in ((f"{key}_min", 0), (f"{key}_max", -1)):
                if name in self.cut_outflow_capacity:
                    cuts[name] = float(np.sum(np.take(rise, end, axis=axis) * self.cut_outflow_capacity[name]))
        exterior += sum(cuts.values())
        result = {
            "source_total_W": float(source.sum()),
            "inlet_conductive_outward_W": inlet,
            "inlet_advective_outward_W": inlet_outflow,
            "outlet_advective_outward_W": outlet,
            "external_outward_W": exterior,
            "board_defect_W": exterior - float(source.sum()),
            "cell_residual_l1_W": float(np.abs(residual).sum()),
            "cell_residual_max_W": float(np.abs(residual).max()),
            "regions": {
                name: {"source_W": float(s), "outward_W": float(d + s), "defect_W": float(d)}
                for name, s, d in zip(self.case.metadata["region_names"], source, defect)
            },
        }
        if self.case.open_cut_boundaries:
            result["advective_outward_W_by_patch"] = {"x_min": inlet_outflow, "x_max": outlet, **cuts}
            result["exhaust_capacity_W_K"] = self.exhaust_capacity
        return result


def _check_mac(case, widths, *, allow_solid_ends, allow_inlet_outflow):
    """检查离散守恒、闭面无穿透，以及两端各自的流向限制。"""
    divergence = np.zeros_like(case.regions, dtype=float)
    for axis, velocity in enumerate(case.velocity):
        lead = np.moveaxis(velocity, axis, 0)
        solid = np.moveaxis(case.regions != 0, axis, 0)
        closed = solid[:-1] | solid[1:]
        tolerance = 1e-9
        if np.any(abs(lead[1:-1][closed]) > tolerance):
            raise ValueError("MAC 参考流速在固体单元侧必须为零")
        end_velocity = lead[[0, -1]]
        end_solid = solid[[0, -1]]
        if np.any(abs(end_velocity[end_solid]) > tolerance):
            raise ValueError("热边界的固体部分不得参与通流")
        if axis == 0:
            has_solid = np.any(solid[[0, -1]])
            if has_solid and not allow_solid_ends:
                raise ValueError("热开口的固体部分不得参与通流")
            if not case.open_cut_boundaries and np.any(lead[-1] < -tolerance):
                raise ValueError("x+ 热出口不支持局部回流")
            if not (allow_inlet_outflow or case.open_cut_boundaries) and np.any(lead[0] < -tolerance):
                raise ValueError("当前 x− 热入口不支持局部流出")
        elif not case.open_cut_boundaries and np.any(abs(end_velocity) > tolerance):
            raise ValueError("MAC 参考流速不得穿过横向壁面")
        spacing = widths[axis].reshape(tuple(-1 if i == axis else 1 for i in range(3)))
        divergence += np.diff(velocity, axis=axis) / spacing
    if np.any(np.abs(divergence[case.regions == 0]) > 1e-7):
        raise ValueError("MAC 参考流速的离散散度不守恒")


def assemble_operator(case, *, advection="upwind", allow_solid_ends=False, allow_inlet_outflow=False):
    """由固体串联热阻和流体冻结面流量组装一方给出、两方反号的通量。"""
    from scipy.sparse import coo_matrix

    if advection not in ("upwind", "sg"):
        raise ValueError("流体离散仅支持 upwind 或 sg 指数拟合")
    widths = [np.diff(edge) for edge in case.edges]
    _check_mac(case, widths, allow_solid_ends=allow_solid_ends, allow_inlet_outflow=allow_inlet_outflow)
    ids = np.arange(case.regions.size).reshape(case.regions.shape)
    k_by_cell = case.conductivity[case.regions]
    rows, cols, values = [], [], []
    for axis, u in enumerate(case.velocity):
        cell, k = np.moveaxis(ids, axis, 0), np.moveaxis(k_by_cell, axis, 0)
        span = widths[axis][:, None, None]
        area = np.multiply.outer(*(w for j, w in enumerate(widths) if j != axis))
        g = area / (0.5 * (span[:-1] / k[:-1] + span[1:] / k[1:]))
        adv = case.capacity * area * np.moveaxis(u, axis, 0)[1:-1]
        if advection == "sg":
            peclet = np.abs(adv) / g
            bernoulli = np.divide(
                peclet, np.expm1(np.minimum(peclet, 700.0)), out=np.ones_like(peclet), where=peclet > 1e-12
            )
            g = g * bernoulli
        a, b = (g + np.maximum(adv, 0.0)).ravel(), (-g + np.minimum(adv, 0.0)).ravel()
        low, high = cell[:-1].ravel(), cell[1:].ravel()
        rows.extend((low, low, high, high))
        cols.extend((low, high, low, high))
        values.extend((a, b, -a, -b))
    section = np.multiply.outer(widths[1], widths[2])
    inlet_fluid = case.regions[0] == 0
    inlet = inlet_fluid * 2 * k_by_cell[0] * section / widths[0][0]
    inlet_outflow = np.zeros_like(inlet)
    if allow_inlet_outflow or case.open_cut_boundaries:
        # 扩散仍采用给定入口温度。显焓用迎风值，局部流出选择内部温升。
        outward_speed = -np.minimum(case.velocity[0][0], 0.0)
        inlet_outflow = case.capacity * outward_speed * section * inlet_fluid
    outlet = case.capacity * case.velocity[0][-1] * section
    cuts = {}
    if case.open_cut_boundaries:
        # 切面绝热。入流使用与温升零点相同的规定温度，只有流出增加对角系数。
        outlet = np.maximum(outlet, 0.0) * (case.regions[-1] == 0)
        for axis, key in enumerate("yz", start=1):
            area = np.multiply.outer(*(w for j, w in enumerate(widths) if j != axis))
            for suffix, end, orientation in (("min", 0, -1), ("max", -1, 1)):
                outward = orientation * np.take(case.velocity[axis], end, axis=axis)
                fluid = np.take(case.regions, end, axis=axis) == 0
                coefficient = case.capacity * area * np.maximum(outward, 0.0) * fluid
                cuts[f"{key}_{suffix}"] = coefficient
                face_cells = np.take(ids, end, axis=axis).ravel()
                rows.append(face_cells)
                cols.append(face_cells)
                values.append(coefficient.ravel())
        if outlet.sum() + inlet_outflow.sum() + sum(coefficient.sum() for coefficient in cuts.values()) <= 0.0:
            raise ValueError("热开口需要正的总排出热容流率")
    elif allow_inlet_outflow and outlet.sum() <= 0.0:
        raise ValueError("x+ 热出口需要正的净流量")
    boundary = np.concatenate((ids[0].ravel(), ids[-1].ravel()))
    rows.append(boundary)
    cols.append(boundary)
    values.append(np.concatenate(((inlet + inlet_outflow).ravel(), outlet.ravel())))
    matrix = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(ids.size, ids.size)
    ).tocsc()
    centers = np.stack(
        np.meshgrid(*[(edge[1:] + edge[:-1]) / 2 for edge in case.edges], indexing="ij"), axis=-1
    )
    volume = np.einsum("i,j,k->ijk", *widths).ravel()
    source = case.source[case.regions.ravel()] * volume
    return PhysicsOperator(
        case, matrix, source, centers.reshape(-1, 3), volume, inlet, inlet_outflow, outlet, advection, cuts
    )
