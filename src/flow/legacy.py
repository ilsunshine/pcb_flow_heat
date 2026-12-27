"""pcb1/pcb2 冻结权重的原生均匀交错离散算子。"""
from __future__ import annotations

import numpy as np
from scipy import sparse
import torch

from ..caseio import CHECKPOINT_PROFILES, digest
from .nonuniform import _grid_coords

OUTER = np.array(((-0.065, -0.015, -0.042), (0.065, 0.035, 0.042)))
DENSITY, MU, MEAN = 1.2, 1.8e-5, 0.12

_CASE_DIGESTS = {
    "pcb1": "e0162212bc87512f9e19cb58d3c0d28b9082d0a877886383397624a3febba96d",
    "pcb2": "4eb2a472cf111faf2e93d8bb254689499e32966b33794a0629f59bd6aaea8cf5",
}
_ORIGINAL_PHYSICS_DIGESTS = {
    "pcb1": "7a24a19abbeb87a7989d84a9be2685885f7be3b9786f890464dced746b36036b",
    "pcb2": "23740017ca5f88699165247b6eb5dddac607bcb8b97334d9dbef915f8123885e",
}


def verify_archive(case, config):
    """用登记的原始物理摘要识别历史终点权重。"""
    profile = case["profile"]
    if (
        profile not in _CASE_DIGESTS
        or config.get("physics_sha256") != _ORIGINAL_PHYSICS_DIGESTS[profile]
        or config.get("case_provenance", {}).get("case") != CHECKPOINT_PROFILES[profile]
        or config.get("grid") != [40, 40, 24]
        or config.get("pressure_gauge") != "zero outlet face"
        or config.get("internal_reference_access") is not False
    ):
        raise ValueError("历史权重与登记的纯物理 pcb1/pcb2 流场不匹配")


def make_physics(case, axes, region, inlet, device):
    """复用原训练层的网格、入口面积均值和按实体排列的坐标特征。"""
    profile = case["profile"]
    if digest(case) != _CASE_DIGESTS[profile]:
        raise ValueError(f"{profile} 兼容模式仅接受发布的物理工况。新几何请用 generic")
    mean = {"pcb1": 0.12, "pcb2": 0.11737}[profile]
    if np.max(np.abs(inlet[..., 0] - _inlet_area_average(axes, mean))) > 1e-13 or np.any(
        inlet[..., 1:] != 0.0
    ):
        raise ValueError("基准入口与已登记的面积平均剖面不一致")
    coarse_axes = tuple(edge[::2] for edge in axes)
    coarse_region = region[::2, ::2, ::2]
    boxes = []
    for tag in range(1, len(case["region_names"])):
        where = np.argwhere(coarse_region == tag)
        lower = where.min(axis=0)
        upper = where.max(axis=0) + 1
        boxes.append(
            (
                case["region_names"][tag],
                np.array(
                    [
                        [line[i] for line, i in zip(coarse_axes, index, strict=True)]
                        for index in (lower, upper)
                    ]
                ),
            )
        )
    # 使用登记的实体坐标，保留原实验中的十进制浮点常量。
    registered = [(item["name"], item["bounds_m"]) for item in case["meta"]["geometry"]]
    if len(registered) != len(boxes) or any(
        name != expected_name or not np.allclose(box, expected_box, rtol=0.0, atol=1e-13)
        for (name, box), (expected_name, expected_box) in zip(boxes, registered, strict=True)
    ):
        raise ValueError("基准网络的实体距离先验与物理区号不一致")
    grid = OpenPCBMAC(coarse_axes, coarse_region, 0.9, inlet_mean=mean, viscosity=MU / DENSITY, bounds=OUTER)
    return MACPhysics(grid, device, density=DENSITY), registered


def _inlet_area_average(axes, mean=MEAN):
    """解析计算给定入口抛物乘积在每个法向面上的面积平均速度。"""
    factors = []
    for edges in axes[1:]:
        normalized = (edges - edges[0]) / np.ptp(edges)
        antiderivative = normalized**2 / 2 - normalized**3 / 3
        factors.append(np.diff(antiderivative) / np.diff(normalized))
    return 36.0 * mean * np.multiply.outer(*factors)


class OpenPCBMAC:
    """有限体积内面速度和开口法向速度均作为压力投影自由度。"""

    def __init__(
        self,
        axes,
        region,
        central_fraction,
        *,
        build_stencils=True,
        inlet_mean=MEAN,
        viscosity=MU / DENSITY,
        bounds=None,
    ):
        """建立壁面速度、真实出口压力条件及离散粘性通量。"""
        self.bounds = OUTER if bounds is None else np.asarray(bounds)
        self.cells, self.edges = np.asarray(region.shape), axes
        self.spacing = (self.bounds[1] - self.bounds[0]) / self.cells
        self.centers = [(edge[1:] + edge[:-1]) / 2.0 for edge in axes]
        self.coords = _grid_coords(self.centers)
        self.fluid = region == 0
        self.viscosity, self.central_fraction, self.inlet_mean = viscosity, central_fraction, inlet_mean
        self.fluid_ids = np.flatnonzero(self.fluid)
        self.npressure = len(self.fluid_ids)
        self.pressure_map = np.full(region.shape, -1, dtype=np.int64)
        self.pressure_map.flat[self.fluid_ids] = np.arange(self.npressure)
        self.shapes, self.face_coords, self.active, self.maps, self.fixed = [], [], [], [], []
        self.indices, self.left_cells, self.right_cells, self.component_slices = [], [], [], []
        grows, gcols, gvals, volume = [], [], [], []
        offset = 0
        for axis in range(3):
            shape = self.cells.copy()
            shape[axis] += 1
            xyz = _grid_coords([axes[d] if d == axis else self.centers[d] for d in range(3)])
            index = np.column_stack(np.unravel_index(np.arange(len(xyz)), shape))
            left, right = index.copy(), index
            left[:, axis] -= 1
            lf, rf = self._fluid_at(left), self._fluid_at(right)
            outlet = (index[:, 0] == self.cells[0]) & lf if axis == 0 else np.zeros(len(xyz), dtype=bool)
            interior = lf & rf
            active = np.flatnonzero(interior | outlet)
            mapping = np.full(len(xyz), -1, dtype=np.int64)
            mapping[active] = offset + np.arange(len(active))
            values = np.zeros(len(xyz))
            if axis == 0:
                values.reshape(shape)[0] = _inlet_area_average(axes, inlet_mean)
            self.shapes.append(tuple(shape))
            self.face_coords.append(xyz)
            self.active.append(active)
            self.maps.append(mapping)
            self.fixed.append(values)
            self.indices.append(index[active])
            self.left_cells.append(left[active])
            self.right_cells.append(right[active])
            self.component_slices.append(slice(offset, offset + len(active)))
            offset += len(active)

            for mask, cells, sign, coeff in (
                (interior, left, -1.0, 1.0),
                (interior, right, 1.0, 1.0),
                (outlet, left, -1.0, 2.0),
            ):
                grows.append(mapping[mask])
                gcols.append(self.pressure_map[tuple(cells[mask].T)])
                gvals.append(np.full(int(mask.sum()), sign * coeff / self.spacing[axis]))
            # 出口速度控制体积为半格，压力梯度与离散散度按体积伴随。
            volume.append(np.where(outlet[active], 0.5, 1.0))
        self.nvelocity = offset
        self.volume_factor = np.concatenate(volume)
        self.gradient = sparse.coo_matrix(
            (np.concatenate(gvals), (np.concatenate(grows), np.concatenate(gcols))),
            shape=(offset, self.npressure),
        ).tocsr()
        if build_stencils:
            self.diffusion, self.diffusion_boundary, self.stencils = self._open_stencils()

    def _open_stencils(self):
        """以共享面通量处理内面、半格壁面及零黏性通量出口。"""
        rows, columns, values, stencils = [], [], [], []
        diagonal, boundary = np.zeros(self.nvelocity), np.zeros(self.nvelocity)
        for comp in range(3):
            index, row = self.indices[comp], self.maps[comp][self.active[comp]]
            for axis in range(3):
                control = self.volume_factor[row] if axis == 0 else np.ones(len(row))
                for direction in (-1, 1):
                    neighbor = index.copy()
                    neighbor[:, axis] += direction
                    valid = ((neighbor >= 0) & (neighbor < self.shapes[comp])).all(axis=1)
                    flat = np.zeros(len(row), dtype=np.int64)
                    flat[valid] = np.ravel_multi_index(tuple(neighbor[valid].T), self.shapes[comp])
                    nmap = np.full(len(row), -1, dtype=np.int64)
                    nmap[valid] = self.maps[comp][flat[valid]]
                    fixed = np.zeros(len(row))
                    fixed[valid] = self.fixed[comp][flat[valid]]
                    right_open = (~valid) & (axis == 0) & (direction == 1)
                    terminal = self.right_cells[comp].copy()
                    terminal[:, 0] = np.minimum(terminal[:, 0], self.cells[0] - 1)
                    if axis == comp:
                        fraction, adv = np.ones(len(row)), None
                    else:
                        left, right = self.left_cells[comp].copy(), terminal.copy()
                        left[:, axis] += direction
                        right[:, axis] += direction
                        fraction = (
                            self._fluid_at(left).astype(float) + self._fluid_at(right).astype(float)
                        ) / 2
                        left, right = self.left_cells[comp].copy(), terminal
                        if direction > 0:
                            left[:, axis] += 1
                            right[:, axis] += 1
                        adv = (
                            np.ravel_multi_index(tuple(left.T), self.shapes[axis]),
                            np.ravel_multi_index(tuple(right.T), self.shapes[axis]),
                        )
                    # 开口之外使用齐次速度梯度，其他横向域外面仍为零速度墙。
                    coefficient = np.where(right_open, 0.0, fraction) / (control * self.spacing[axis] ** 2)
                    wall_coefficient = np.where(right_open, 0.0, 2 * (1 - fraction)) / (
                        control * self.spacing[axis] ** 2
                    )
                    unknown = nmap >= 0
                    rows.append(row[unknown])
                    columns.append(nmap[unknown])
                    values.append(coefficient[unknown])
                    diagonal[row] -= coefficient + wall_coefficient
                    boundary[row] += coefficient * fixed
                    stencils.append((comp, axis, direction, nmap, fixed, fraction, adv, right_open, control))
        rows.append(np.arange(self.nvelocity))
        columns.append(np.arange(self.nvelocity))
        values.append(diagonal)
        matrix = sparse.coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(self.nvelocity, self.nvelocity),
        ).tocsr()
        return matrix, boundary, stencils

    def advection(self, velocity):
        """以 MAC 面速度构造守恒对流通量，开口使用单侧零梯度外推。"""
        faces = self.full_faces(velocity)
        result = np.zeros(self.nvelocity)
        for comp, axis, direction, neighbor_map, fixed, fraction, adv, outlet, control in self.stencils:
            group = self.component_slices[comp]
            center = velocity[group]
            neighbor = fixed.copy()
            internal = neighbor_map >= 0
            neighbor[internal] = velocity[neighbor_map[internal]]
            neighbor[outlet] = center[outlet]
            normal = (
                (center + neighbor) / 2 if adv is None else (faces[axis][adv[0]] + faces[axis][adv[1]]) / 2
            )
            upstream = np.where(direction * normal >= 0.0, center, neighbor)
            flux = normal * (
                self.central_fraction * (center + neighbor) / 2 + (1.0 - self.central_fraction) * upstream
            )
            result[group] += (
                direction * np.where((fraction > 0.0) | outlet, flux, 0.0) / (control * self.spacing[axis])
            )
        return result

    def momentum_rhs(self, velocity, pressure):
        """返回含惯性、黏性和开口压力的稳态离散动量缺陷。"""
        return (
            -self.advection(velocity)
            + self.viscosity * (self.diffusion @ velocity + self.diffusion_boundary)
            - self.gradient @ pressure
        )

    def _fluid_at(self, indexes):
        """查询整数单元坐标，域外统一视为非流体。"""
        valid = np.all((indexes >= 0) & (indexes < self.cells), axis=1)
        result = np.zeros(len(indexes), dtype=bool)
        result[valid] = self.fluid[tuple(indexes[valid].T)]
        return result

    def full_faces(self, velocity):
        """恢复包括严格给定法向边界的原生 MAC 速度数组。"""
        fields = [v.copy() for v in self.fixed]
        for axis in range(3):
            fields[axis][self.active[axis]] = velocity[self.component_slices[axis]]
        return fields

    def divergence(self, velocity):
        """从原生公共面的唯一法向通量计算每个压力体积的散度。"""
        fields = self.full_faces(velocity)
        result = np.zeros(tuple(self.cells))
        for axis in range(3):
            result += np.diff(fields[axis].reshape(self.shapes[axis]), axis=axis) / self.spacing[axis]
        return result.reshape(-1)[self.fluid_ids]

    def cell_velocity(self, velocity):
        """从相邻面法向速度线性重建体心向量，明确保留重建误差。"""
        result = []
        for axis, field in enumerate(self.full_faces(velocity)):
            shaped = field.reshape(self.shapes[axis])
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[axis] = slice(None, -1)
            b[axis] = slice(1, None)
            result.append(((shaped[tuple(a)] + shaped[tuple(b)]) / 2).reshape(-1)[self.fluid_ids])
        return np.column_stack(result)


class MACPhysics:
    """在公共面上实现守恒离散应力和独立连续性缺陷。"""

    def __init__(self, grid, device, *, density):
        """固定控制体、面和压力的索引，物理场以 SI 表示。"""
        self.grid, self.device = grid, device
        self.tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
        self.index = lambda a: torch.as_tensor(a, device=device, dtype=torch.long)
        n = grid.nvelocity
        offsets = np.cumsum([0, *(len(axis) for axis in grid.fixed)])
        self.offsets = offsets.tolist()
        maps = np.concatenate(grid.maps)
        self.face_map = self.index(np.where(maps < 0, n, maps))
        self.face_fixed = self.tensor(np.concatenate(grid.fixed))
        self.liquid = self.index(grid.fluid_ids)
        velocity_xyz = np.concatenate(
            [coords[rows] for coords, rows in zip(grid.face_coords, grid.active, strict=True)]
        )
        self.points = self.tensor(np.concatenate((velocity_xyz, grid.coords[grid.fluid_ids])))
        self.component = self.index(
            np.concatenate([np.full(len(rows), axis) for axis, rows in enumerate(grid.active)])
        )
        self.u_rows = self.index(np.arange(n))
        self.volume = self.tensor(grid.volume_factor)
        self.scale_x = float(np.ptp(grid.bounds[:, 0]))
        self.density = density

        self.scale_u = grid.inlet_mean
        self.scale_p = self.scale_u**2

        lo, hi, inv = [], [], []
        for axis in range(3):
            a, b = grid.left_cells[axis], grid.right_cells[axis]
            at_outlet = b[:, 0] == grid.cells[0]
            valid = np.where(at_outlet[:, None], a, b)
            lo.append(grid.pressure_map[tuple(a.T)])
            hi.append(np.where(at_outlet, grid.npressure, grid.pressure_map[tuple(valid.T)]))
            inv.append(np.where(at_outlet, 2.0, 1.0) / grid.spacing[axis])
        self.pressure_lo, self.pressure_hi = self.index(np.concatenate(lo)), self.index(np.concatenate(hi))
        self.pressure_gradient_scale = self.tensor(np.concatenate(inv))
        matrix = grid.diffusion
        self.diffusion_bias = self.tensor(grid.diffusion_boundary)
        self.diffusion = torch.sparse_csr_tensor(
            self.index(matrix.indptr),
            self.index(matrix.indices),
            self.tensor(matrix.data),
            size=matrix.shape,
            device=device,
        )

        neighbors = np.empty((6, n), dtype=int)
        fixed_values = np.zeros((6, n))
        adv_a, adv_b = np.zeros((6, n), dtype=int), np.zeros((6, n), dtype=int)
        local = np.zeros((6, n), dtype=bool)
        signs, scales = np.empty((6, n)), np.zeros((6, n))
        for comp, axis, direction, nmap, fixed, fraction, adv, terminal, control in grid.stencils:
            group = grid.component_slices[comp]
            row = 2 * axis + (direction > 0)
            ids = np.arange(group.start, group.stop)
            neighbors[row, group] = np.where(terminal, ids, np.where(nmap < 0, n, nmap))
            fixed_values[row, group] = fixed
            if adv is None:
                local[row, group] = True
            else:
                adv_a[row, group], adv_b[row, group] = (j + offsets[axis] for j in adv)
            signs[row, group] = direction
            scales[row, group] = ((fraction > 0.0) | terminal) * direction / (control * grid.spacing[axis])
        self.neighbor, self.neighbor_fixed = self.index(neighbors), self.tensor(fixed_values)
        self.adv_a, self.adv_b = self.index(adv_a), self.index(adv_b)
        self.adv_local = torch.as_tensor(local, device=device)
        self.direction, self.adv_scale = self.tensor(signs), self.tensor(scales)
        self.velocity_lift, self.pressure_lift = self._boundary_lift()

    def _boundary_lift(self):
        """由入口截面、开口面积和水力直径产生无内部场的初值。"""
        g = self.grid
        shape = g.fixed[0].reshape(g.shapes[0])[0]
        mask = np.zeros(np.prod(g.shapes[0]), dtype=bool)
        mask[g.active[0]] = True
        profile = mask.reshape(g.shapes[0])[1:] * shape
        axial = np.zeros(g.shapes[0])
        axial[1:] = profile * (shape.sum() / profile.sum(axis=(1, 2)))[:, None, None]
        self.axial_count = len(g.active[0])
        self.sections = self.index(np.unravel_index(g.active[0], g.shapes[0])[0] - 1)
        axial_lift = self.tensor(axial.ravel()[g.active[0]])
        self.section_weights = axial_lift / float(shape.sum())
        velocity = torch.cat((axial_lift, self.tensor(np.zeros(g.nvelocity - self.axial_count))))
        span = g.bounds[1, 1:] - g.bounds[0, 1:]
        hydraulic = 2.0 * np.prod(span) / span.sum()
        pressure = (
            32.0
            * g.viscosity
            * self.scale_u
            * (g.bounds[1, 0] - self.points[g.nvelocity :, 0])
            / hydraulic**2
        )
        return velocity, pressure

    def corrected(self, delta):
        """用一个截面标量保持给定通流量，不解内部流场。"""
        axial = delta[: self.axial_count]
        flux = axial.new_zeros(int(self.grid.cells[0])).index_add(0, self.sections, axial)
        reduced = axial - self.section_weights * flux[self.sections]
        return self.velocity_lift + torch.cat((reduced, delta[self.axial_count :]))

    def faces(self, u):
        """恢复包含规定入口和固体墙法向值的公共面。"""
        return torch.cat((u, u.new_zeros(1)))[self.face_map] + self.face_fixed

    def equation(self, u, p, viscosity_factor=1.0):
        """计算守恒对流、真实扩散、固定规约压力和连续性。"""
        full = self.faces(u)
        other = torch.cat((u, u.new_zeros(1)))[self.neighbor] + self.neighbor_fixed
        average = (u[None, :] + other) * 0.5
        transport = torch.where(self.adv_local, average, (full[self.adv_a] + full[self.adv_b]) * 0.5)
        upwind = torch.where(self.direction * transport >= 0.0, u[None, :], other)
        theta = self.grid.central_fraction
        convective = (self.adv_scale * transport * (theta * average + (1.0 - theta) * upwind)).sum(dim=0)
        viscous = (
            self.grid.viscosity
            * viscosity_factor
            * (torch.sparse.mm(self.diffusion, u[:, None])[:, 0] + self.diffusion_bias)
        )
        # 出口半控制体的外向项为 2(p_b/rho - nu * du_n/dn)/dx。两种已登记的齐次出口都使该总项为零。
        pp = torch.cat((p, p.new_zeros(1)))
        pressure = (pp[self.pressure_hi] - pp[self.pressure_lo]) * self.pressure_gradient_scale
        divergence = sum(
            full[self.offsets[a] : self.offsets[a + 1]].view(self.grid.shapes[a]).diff(dim=a)
            / self.grid.spacing[a]
            for a in range(3)
        ).ravel()[self.liquid]
        return convective - viscous + pressure, divergence
