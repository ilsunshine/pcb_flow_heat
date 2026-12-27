"""正交变步长交错控制体的纯物理流场残差。"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import label
import torch


def _grid_coords(axes):
    """按 C 顺序生成张量积节点坐标。"""
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _validate(axes, region, central_fraction, inlet, viscosity):
    """校验三轴坐标、区域拓扑、对流混合比例和 SI 物性。"""
    if (
        len(axes) != 3
        or region.ndim != 3
        or min(region.shape) < 2
        or any(
            edge.shape != (count + 1,) or not np.isfinite(edge).all() or np.any(np.diff(edge) <= 0.0)
            for count, edge in zip(region.shape, axes, strict=True)
        )
    ):
        raise ValueError("三轴网格须为有限严格递增边坐标，每轴至少两个单元且与区域形状一致")
    if (
        region.dtype.kind not in "biuf"
        or not np.isfinite(region).all()
        or np.any(region < 0)
        or np.any(region != np.floor(region))
        or not (region[0] == 0).any()
        or not (region[-1] == 0).any()
        or label(region == 0)[1] != 1
    ):
        raise ValueError("需要非负整数区域标签和贯通两个开口的单个连通流体域")
    if (
        inlet.shape != (*region.shape[1:], 3)
        or not np.isfinite(inlet).all()
        or np.any(inlet[region[0] != 0] != 0.0)
    ):
        raise ValueError("入口须给定有限三分量速度，封闭位置为零")
    if (
        not np.isfinite([central_fraction, viscosity]).all()
        or not 0.0 <= central_fraction <= 1.0
        or viscosity <= 0.0
    ):
        raise ValueError("对流混合应在 [0,1] 内，运动黏度须为正")


class NonuniformGrid:
    """用双精度构建压力单元、自由面、湿壁与出口半格的共享几何。"""

    def __init__(self, axes, region, central_fraction, *, inlet_velocity, viscosity, cut_velocity=None, outlet_offset=None):
        """只保留流体压力、内面法向速度和出口法向速度自由度。"""
        region = np.asarray(region)
        self.edges = tuple(np.array(edge, dtype=float, copy=True) for edge in axes)
        self.inlet_velocity = np.asarray(inlet_velocity, dtype=float)
        self.cut_velocity = cut_velocity
        self.outlet_offset = outlet_offset
        _validate(self.edges, region, central_fraction, self.inlet_velocity, viscosity)
        self.viscosity, self.central_fraction = viscosity, central_fraction
        self.cells = np.array(region.shape)
        self.bounds = np.array([[line[i] for line in self.edges] for i in (0, -1)])
        self.widths = tuple(np.diff(line) for line in self.edges)
        self.centers = tuple(
            line[:-1] + 0.5 * width for line, width in zip(self.edges, self.widths, strict=True)
        )
        self.coords = _grid_coords(self.centers)
        self.fluid = region == 0
        self.fluid_ids = np.flatnonzero(self.fluid)
        self.npressure = len(self.fluid_ids)
        self.pressure_map = np.full(region.shape, -1, dtype=np.int64)
        self.pressure_map.flat[self.fluid_ids] = np.arange(self.npressure)
        self.section_area = np.multiply.outer(*self.widths[1:])
        self.inlet_mean = float(
            (self.inlet_velocity[..., 0] * self.section_area).sum() / self.section_area[self.fluid[0]].sum()
        )
        if self.inlet_mean <= 0.0:
            raise ValueError("入口须有正向净通量")
        self.p_volume = (self.widths[0][:, None, None] * self.section_area).ravel()[self.fluid_ids]
        self.shapes, self.face_coords, self.active, self.maps, self.fixed = [], [], [], [], []
        self.indices, self.left_cells, self.right_cells, self.component_slices = [], [], [], []
        self._faces_and_gradient()
        self.gradient_bias = np.zeros(self.nvelocity)
        if self.outlet_offset is not None:
            outlet = self.pressure_hi < 0
            self.gradient_bias[outlet] = self.outlet_offset[self.fluid[-1]] / self.dual_span[outlet]
        self._stencils()

    def _faces_and_gradient(self):
        """以面面积乘两侧半宽之和构造对偶体积，出口只取上游半宽。"""
        offset = 0
        lo, hi, spans, areas, right_weights = [], [], [], [], []
        for axis in range(3):
            lines = list(self.centers)
            lines[axis] = self.edges[axis]
            xyz = _grid_coords(lines)
            shape = tuple(map(len, lines))
            pad = [(0, 0)] * 3
            pad[axis] = (1, 0)
            left = np.pad(self.pressure_map, pad, constant_values=-1)
            pad[axis] = (0, 1)
            right = np.pad(self.pressure_map, pad, constant_values=-1)
            active = (left >= 0) & (right >= 0)
            fixed = np.zeros(shape)
            if axis == 0:
                active[-1] = self.fluid[-1]
                fixed[0] = self.inlet_velocity[..., 0]
            elif self.cut_velocity is not None:
                for side, pos in (("_min", 0), ("_max", -1)):
                    patch = self.cut_velocity["xyz"[axis] + side]
                    np.moveaxis(fixed, axis, 0)[pos] = patch[..., axis]
            ids = np.flatnonzero(active)
            mapping = np.full(len(xyz), -1, dtype=np.int64)
            mapping[ids] = offset + np.arange(len(ids))
            index = np.column_stack(np.unravel_index(ids, shape))
            lower = index.copy()
            lower[:, axis] -= 1
            self.component_slices.append(slice(offset, offset + len(ids)))
            self.shapes.append(shape)
            self.face_coords.append(xyz)
            self.active.append(ids)
            self.maps.append(mapping)
            self.fixed.append(fixed.ravel())
            self.indices.append(index)
            self.left_cells.append(lower)
            self.right_cells.append(index)
            offset += len(ids)
            lo.append(left[active])
            hi.append(right[active])
            h_left = self.widths[axis][lower[:, axis]]
            h_right = np.append(self.widths[axis], 0.0)[index[:, axis]]
            spans.append(0.5 * (h_left + h_right))
            right_weights.append(h_right / (h_left + h_right))
            areas.append(np.prod([h[index[:, d]] for d, h in enumerate(self.widths) if d != axis], axis=0))
        self.nvelocity = offset
        self.pressure_lo, self.pressure_hi = np.concatenate(lo), np.concatenate(hi)
        self.dual_span = np.concatenate(spans)
        self.right_share = np.concatenate(right_weights)
        self.face_area = np.concatenate(areas)
        self.u_volume = self.face_area * self.dual_span
        interior = self.pressure_hi >= 0
        ids = np.arange(offset)
        rows = np.r_[ids, ids[interior]]
        cols = np.r_[self.pressure_lo, self.pressure_hi[interior]]
        data = np.r_[-1.0 / self.dual_span, 1.0 / self.dual_span[interior]]
        self.gradient = sparse.csr_matrix((data, (rows, cols)), shape=(offset, self.npressure))
        self.offsets = np.cumsum([0, *(len(face) for face in self.fixed)])

    def _transverse_face(self, comp, axis, sign):
        """按相邻半单元的实际宽度分配两个法向输运子面与湿壁比例。"""
        group = self.component_slices[comp]
        right_share = self.right_share[group]
        fraction = np.zeros(len(right_share))
        ids = []
        for index, share in (
            (self.left_cells[comp], 1.0 - right_share),
            (self.right_cells[comp], right_share),
        ):
            # 出口面法向控制体只有左条带，右条带权重为零。
            adjacent = index.copy()
            adjacent[:, 0] = adjacent[:, 0].clip(max=self.cells[0] - 1)
            edge = adjacent.copy()
            edge[:, axis] += int(sign > 0)
            ids.append(self.offsets[axis] + np.ravel_multi_index(tuple(edge.T), self.shapes[axis]))
            adjacent[:, axis] += sign
            valid = (adjacent[:, axis] >= 0) & (adjacent[:, axis] < self.cells[axis])
            fraction[valid] += share[valid] * self.fluid[tuple(adjacent[valid].T)]
        return fraction, ids

    def _stencils(self):
        """建立六方向共享输运通量和体积归一化的黏性矩阵。"""
        n = self.nvelocity
        diagonal, boundary = np.zeros(n), np.zeros(n)
        rows, cols, coeffs = [], [], []
        self.neighbor = np.full((6, n), n, dtype=np.int64)
        self.neighbor_fixed = np.zeros((6, n))
        self.adv_a = np.zeros((6, n), dtype=np.int64)
        self.adv_b = np.zeros((6, n), dtype=np.int64)
        self.local = np.zeros((6, n), dtype=bool)
        self.mix, self.adv_scale = np.zeros((6, n)), np.zeros((6, n))
        for comp, index in enumerate(self.indices):
            group = self.component_slices[comp]
            ids = np.arange(group.start, group.stop)
            for axis in range(3):
                normal = comp == axis
                width = self.dual_span[group] if normal else self.widths[axis][index[:, axis]]
                line = self.edges[axis] if normal else self.centers[axis]
                for sign in (-1, 1):
                    row = (2 * axis + int(sign > 0), group)
                    across = index.copy()
                    across[:, axis] += sign
                    valid = (across[:, axis] >= 0) & (across[:, axis] < len(line))
                    outlet = (~valid) & (axis == 0) & (sign > 0)
                    flat = np.ravel_multi_index(tuple(across[valid].T), self.shapes[comp])
                    other = np.full(len(ids), -1, dtype=np.int64)
                    other[valid] = self.maps[comp][flat]
                    free = other >= 0
                    self.neighbor[row][free] = other[free]
                    self.neighbor[row][outlet] = ids[outlet]
                    self.neighbor_fixed[row][valid] = self.fixed[comp][flat]
                    distance = width.copy()
                    distance[valid] = abs(line[across[valid, axis]] - line[index[valid, axis]])
                    if normal:
                        self.local[row] = True
                        fraction = np.ones(len(ids))
                        self.mix[row] = 0.5
                    else:
                        fraction, (self.adv_a[row], self.adv_b[row]) = self._transverse_face(comp, axis, sign)
                        self.mix[row] = 0.5 * width / distance
                    if not normal and ((axis == 0 and sign < 0) or (axis != 0 and self.cut_velocity is not None)):
                        # 对偶面跨两个切向格，按格心距离内插。x+ 处的半格只有一条带。
                        inlet = ~valid
                        a = self.left_cells[comp][inlet]
                        b = self.right_cells[comp][inlet]
                        b[:, 0] = np.minimum(b[:, 0], self.cells[0] - 1)
                        ratio = self.right_share[group][inlet]
                        name = "xyz"[axis] + ("_min" if sign < 0 else "_max")
                        values = self.inlet_velocity if axis == 0 else self.cut_velocity[name]
                        va = values[tuple(np.delete(a, axis, 1).T) + (comp,)]
                        vb = values[tuple(np.delete(b, axis, 1).T) + (comp,)]
                        self.neighbor_fixed[row][inlet] = ratio * va + (1.0 - ratio) * vb
                        self.mix[row][inlet] = 1.0
                        fraction[inlet] = 1.0
                        distance[inlet] = 0.5 * width[inlet]
                    # 零法向速度梯度出口不另加黏性力。约化牵引下它与外侧压力合力为零。
                    open_coefficient = np.where(outlet, 0.0, fraction / (width * distance))
                    wall_coefficient = np.where(outlet, 0.0, 2.0 * (1.0 - fraction) / width**2)
                    rows.append(ids[free])
                    cols.append(other[free])
                    coeffs.append(open_coefficient[free])
                    diagonal[group] -= open_coefficient + wall_coefficient
                    boundary[group] += open_coefficient * self.neighbor_fixed[row]
                    # 法向速度已包含两条带的有效面积比例，固壁条带贡献零通量。
                    self.adv_scale[row] = sign * ((fraction > 0.0) | outlet) / width
        rows.append(np.arange(n))
        cols.append(np.arange(n))
        coeffs.append(diagonal)
        self.diffusion = sparse.csr_matrix(
            (np.concatenate(coeffs), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
        )
        self.diffusion_boundary = boundary

    def full_faces(self, u):
        """在原网格面上恢复固定入口、零壁法向值和自由速度分量。"""
        if np.shape(u) != (self.nvelocity,):
            raise ValueError("面速度应按原生自由度展平")
        values = [face.copy() for face in self.fixed]
        for a, face in enumerate(values):
            face[self.active[a]] = u[self.component_slices[a]]
        return values

    def cell_velocity(self, u):
        """在各个原生流体格中心取相对两面法向分量的算术平均。"""
        result = []
        for axis, face in enumerate(self.full_faces(u)):
            a, b = [slice(None)] * 3, [slice(None)] * 3
            a[axis], b[axis] = slice(None, -1), slice(1, None)
            values = face.reshape(self.shapes[axis])
            result.append(0.5 * (values[tuple(a)] + values[tuple(b)]).ravel()[self.fluid_ids])
        return np.column_stack(result)

    def divergence(self, u):
        """按唯一共享面通量差除以各压力单元的实际体积。"""
        result = np.zeros(tuple(self.cells))
        for axis, face in enumerate(self.full_faces(u)):
            shape = [1, 1, 1]
            shape[axis] = -1
            result += np.diff(face.reshape(self.shapes[axis]), axis=axis) / self.widths[axis].reshape(shape)
        return result.ravel()[self.fluid_ids]

    def advection(self, u):
        """用面积加权输运速度、距离插值及迎风混合计算守恒对流。"""
        faces = np.concatenate(self.full_faces(u))
        other = np.append(u, 0.0)[self.neighbor] + self.neighbor_fixed
        interpolated = (1.0 - self.mix) * u + self.mix * other
        cross = (1.0 - self.right_share) * faces[self.adv_a] + self.right_share * faces[self.adv_b]
        transport = np.where(self.local, interpolated, cross)
        upwind = np.where(self.adv_scale * transport >= 0.0, u, other)
        value = self.central_fraction * interpolated + (1.0 - self.central_fraction) * upwind
        return (self.adv_scale * transport * value).sum(axis=0)

    def momentum_rhs(self, u, p):
        """返回与现有 CPU 审计接口同号的稳态右端，压力为 p/rho。"""
        if np.shape(u) != (self.nvelocity,) or np.shape(p) != (self.npressure,):
            raise ValueError("速度和运动学压力须按本算例的原生自由度展平")
        viscous = self.viscosity * (self.diffusion @ u + self.diffusion_boundary)
        return viscous - self.advection(u) - self.gradient @ p - self.gradient_bias


class NonuniformMACPhysics:
    """把非均匀几何常量移入 PyTorch，保留面速度和压力的完整梯度。"""

    def __init__(self, grid, device, *, density, outlet_pressure, dtype=torch.float32):
        """按当前算例指定物性与出口类型，登记网络和体积加权损失所需字段。"""
        if (
            not np.isfinite([density, outlet_pressure]).all()
            or density <= 0
            or dtype not in {torch.float32, torch.float64}
        ):
            raise ValueError("需要有限静压、正密度和单精度或双精度浮点")
        self.grid, self.device, self.dtype = grid, torch.device(device), dtype
        self.density, self.outlet_pressure = density, outlet_pressure
        self.scale_x, self.scale_u = float(np.ptp(grid.bounds[:, 0])), grid.inlet_mean
        self.scale_p, self.acceleration = self.scale_u**2, self.scale_u**2 / self.scale_x
        self.u_rows = self.index(np.arange(grid.nvelocity))
        self.component = self.index(np.repeat(np.arange(3), [len(v) for v in grid.active]))
        self.liquid = self.index(grid.fluid_ids)
        self.offsets = grid.offsets.tolist()
        velocity_points = [grid.face_coords[a][grid.active[a]] for a in range(3)]
        self.points = self.tensor(np.vstack((*velocity_points, grid.coords[grid.fluid_ids])))
        self.u_volume, self.p_volume = self.tensor(grid.u_volume), self.tensor(grid.p_volume)
        self.volume = self.u_volume / self.u_volume.mean()
        self.mass_weight = self.p_volume / self.p_volume.mean()
        self.width = [self.tensor(h) for h in grid.widths]
        maps = np.concatenate(grid.maps)
        self.face_map = self.index(np.where(maps >= 0, maps, grid.nvelocity))
        self.face_fixed = self.tensor(np.concatenate(grid.fixed))
        self.pressure_lo = self.index(grid.pressure_lo)
        self.pressure_hi = self.index(np.where(grid.pressure_hi >= 0, grid.pressure_hi, grid.npressure))
        self.pressure_gradient_scale = self.tensor(1.0 / grid.dual_span)
        self.pressure_bias = self.tensor(grid.gradient_bias) if grid.outlet_offset is not None else None
        self.neighbor = self.index(grid.neighbor)
        self.neighbor_fixed = self.tensor(grid.neighbor_fixed)
        self.adv_a, self.adv_b = self.index(grid.adv_a), self.index(grid.adv_b)
        self.adv_local = torch.as_tensor(grid.local, device=self.device)
        self.adv_scale = self.tensor(grid.adv_scale)
        self.mix, self.adv_mix = self.tensor(grid.mix), self.tensor(grid.right_share)
        matrix = grid.diffusion
        self.diffusion = torch.sparse_csr_tensor(
            self.index(matrix.indptr),
            self.index(matrix.indices),
            self.tensor(matrix.data),
            size=matrix.shape,
            device=self.device,
        )
        self.diffusion_bias = self.tensor(grid.diffusion_boundary)
        self.velocity_lift, self.pressure_lift = self._boundary_lift()

    def tensor(self, values):
        """按模型指定精度和设备转换几何及物理常量。"""
        return torch.as_tensor(values, dtype=self.dtype, device=self.device)

    def index(self, values):
        """构造设备上的长整型索引。"""
        return torch.as_tensor(values, dtype=torch.long, device=self.device)

    def _boundary_lift(self):
        """逐截面用实际面积归一化给定入口形状，并构造水力直径压力尺度。"""
        g = self.grid
        shape = g.fixed[0].reshape(g.shapes[0])[0]
        flux = float((shape * g.section_area).sum())
        self.axial_count = len(g.active[0])
        x, y, z = g.indices[0].T
        area = g.section_area[y, z]
        profile = shape[y, z].copy()
        section_area = np.bincount(x - 1, weights=area, minlength=g.cells[0])
        section_flux = np.bincount(x - 1, weights=area * profile, minlength=g.cells[0])
        if np.any(section_area <= 0.0):
            raise ValueError("轴向存在完全闭合截面")
        # 偏置入口和横向错位的流道可能没有直接轴向重叠，用该截面的开口面积作初值。
        empty = section_flux <= 0.0
        profile[empty[x - 1]] = 1.0
        section_flux[empty] = section_area[empty]
        self.sections = self.index(x - 1)
        self.section_area = self.tensor(area)
        if g.cut_velocity is None:
            axial = self.tensor(profile * (flux / section_flux[x - 1]))
            self.section_weights = axial / flux
        else:
            # 对每个 x 薄层积分连续性。轴向净流量应扣除此前所有侧面有向流量。
            side = np.zeros(g.cells[0])
            for a, d in ((1, 2), (2, 1)):
                hi = g.cut_velocity["xyz"[a] + "_max"][..., a]
                lo = g.cut_velocity["xyz"[a] + "_min"][..., a]
                side += g.widths[0] * ((hi - lo) @ g.widths[d])
            target = flux - np.cumsum(side)
            self.flux_targets = self.tensor(np.r_[flux, target])
            self.section_weights = self.tensor(profile / section_flux[x - 1])
            axial = self.tensor(profile * (target / section_flux)[x - 1])
        velocity = torch.cat((axial, axial.new_zeros(g.nvelocity - self.axial_count)))
        span = np.ptp(g.bounds[:, 1:], axis=0)
        hydraulic = 2.0 * np.prod(span) / span.sum()
        pressure = (
            32.0
            * g.viscosity
            * self.scale_u
            * (g.bounds[1, 0] - self.points[g.nvelocity :, 0])
            / hydraulic**2
        )
        if g.outlet_offset is not None:
            # 令出口压力门函数逼近给定空间分布，不使用任何内部数据。
            offset = np.broadcast_to(g.outlet_offset, g.fluid.shape)[g.fluid]
            dist = (g.bounds[1, 0] - self.points[g.nvelocity :, 0]) / hydraulic
            pressure = pressure + self.tensor(offset) * torch.exp(-dist)
        return velocity, pressure

    def corrected(self, delta):
        """投影每个截面的面积加权速度增量，满足含侧向交换的净通量约束。"""
        if delta.shape != (self.grid.nvelocity,):
            raise ValueError("速度增量应按原生自由度展平")
        axial = delta[: self.axial_count]
        flux = axial.new_zeros(int(self.grid.cells[0])).index_add(0, self.sections, axial * self.section_area)
        reduced = axial - self.section_weights * flux[self.sections]
        return self.velocity_lift + torch.cat((reduced, delta[self.axial_count :]))

    def faces(self, u):
        """恢复全部交错速度面，并保留网络输出张量的计算图。"""
        if u.shape != (self.grid.nvelocity,):
            raise ValueError("面速度应按原生自由度展平")
        return torch.cat((u, u.new_zeros(1)))[self.face_map] + self.face_fixed

    def section_flux(self, u):
        """返回含入口、出口的各轴向截面体积流量，单位 m³/s。"""
        axial = self.faces(u)[: self.offsets[1]].view(self.grid.shapes[0])
        return (axial * self.width[1][:, None] * self.width[2]).sum(dim=(1, 2))

    def equation(self, u, p, viscosity_factor=1.0):
        """计算守恒对流、应力合力及原网格局部散度，可对两组未知量反传。"""
        if u.shape != (self.grid.nvelocity,) or p.shape != (self.grid.npressure,):
            raise ValueError("速度和运动学压力须按本算例的原生自由度展平")
        full = self.faces(u)
        other = torch.cat((u, u.new_zeros(1)))[self.neighbor] + self.neighbor_fixed
        interpolated = torch.lerp(u[None, :], other, self.mix)
        transport = torch.where(
            self.adv_local, interpolated, torch.lerp(full[self.adv_a], full[self.adv_b], self.adv_mix)
        )
        upwind = torch.where(self.adv_scale * transport >= 0.0, u[None, :], other)
        value = torch.lerp(upwind, interpolated, self.grid.central_fraction)
        convection = (self.adv_scale * transport * value).sum(dim=0)
        viscous = (
            self.grid.viscosity
            * viscosity_factor
            * (torch.sparse.mm(self.diffusion, u[:, None])[:, 0] + self.diffusion_bias)
        )
        # 外侧压力和黏性法向通量的组合为零，出口速度控制体宽度是末格的一半。
        pp = torch.cat((p, p.new_zeros(1)))
        gradient = (pp[self.pressure_hi] - pp[self.pressure_lo]) * self.pressure_gradient_scale
        if self.pressure_bias is not None:
            gradient = gradient + self.pressure_bias
        divergence = u.new_zeros(tuple(self.grid.cells))
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = -1
            faces = full[self.offsets[axis] : self.offsets[axis + 1]].view(self.grid.shapes[axis])
            divergence = divergence + faces.diff(dim=axis) / self.width[axis].view(shape)
        return convection - viscous + gradient, divergence.ravel()[self.liquid]
