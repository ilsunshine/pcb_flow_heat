"""神经速度的参考无关守恒投影及热输运交接。"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .prolong import _faces, _fine_outlet, _pack, prolong
from .legacy import OpenPCBMAC


def _incidence(edges, fluid):
    """用真实非均匀网格构造面面积和流体单元入射矩阵。"""
    volumes = np.einsum("i,j,k->ijk", *(np.diff(edge) for edge in edges))
    shape = fluid.shape
    ids = np.argwhere(fluid)
    lookup = np.full(shape, -1, dtype=np.int64)
    lookup[fluid] = np.arange(len(ids))
    row, column, data, areas, distances, low_faces, high_faces, axes, cell_face = ([] for _ in range(9))
    offset = 0
    inlet, outlet, active = [], [], []
    for axis in range(3):
        face_shape = tuple(size + (d == axis) for d, size in enumerate(shape))
        indexes = np.indices(face_shape).reshape(3, -1).T
        rows = len(indexes)
        lower = np.column_stack([edges[d][indexes[:, d]] for d in range(3)])
        upper = np.column_stack([edges[d][indexes[:, d] + (d != axis)] for d in range(3)])
        area = np.prod(np.delete(upper - lower, axis, axis=1), axis=1)
        side_ids = []
        for shift, sign in ((-1, 1.0), (0, -1.0)):
            adjacent = indexes.copy()
            adjacent[:, axis] += shift
            valid = (adjacent[:, axis] >= 0) & (adjacent[:, axis] < shape[axis])
            actual = np.full(rows, -1, dtype=np.int64)
            actual[valid] = lookup[tuple(adjacent[valid].T)]
            side_ids.append(actual)
            use = actual >= 0
            row.extend(actual[use])
            column.extend(np.flatnonzero(use) + offset)
            data.extend(np.full(np.count_nonzero(use), sign))
        left, right = side_ids
        internal = (left >= 0) & (right >= 0)
        incoming = (indexes[:, axis] == 0) & (right >= 0) if axis == 0 else np.zeros(rows, dtype=bool)
        outgoing = (
            (indexes[:, axis] == shape[axis]) & (left >= 0) if axis == 0 else np.zeros(rows, dtype=bool)
        )
        center = 0.5 * (edges[axis][1:] + edges[axis][:-1])
        spacings = np.r_[center[0] - edges[axis][0], np.diff(center), edges[axis][-1] - center[-1]]
        distances.extend(spacings[indexes[:, axis]])
        for shift in (0, 1):
            faces = ids.copy()
            faces[:, axis] += shift
            cell_face.append(offset + np.ravel_multi_index(faces.T, face_shape))
        areas.extend(area)
        low_faces.extend(lower)
        high_faces.extend(upper)
        axes.extend(np.full(rows, axis))
        inlet.extend(incoming)
        outlet.extend(outgoing)
        active.extend(internal | outgoing)
        offset += rows
    matrix = sparse.coo_matrix((data, (row, column)), shape=(len(ids), offset)).tocsr()
    return (
        matrix,
        volumes[fluid],
        np.asarray(areas),
        np.asarray(distances),
        np.asarray(low_faces),
        np.asarray(high_faces),
        np.asarray(axes),
        np.asarray(inlet),
        np.asarray(outlet),
        np.asarray(active),
        np.asarray(cell_face).T,
    )


def _project(matrix, area, distance, active, flux):
    """最小化面通量修正，严格守恒并固定出口压力修正规约。"""
    restrict = matrix[:, active]
    inverse_energy = area[active] / distance[active]
    system = (restrict @ sparse.diags(inverse_energy) @ restrict.T).tocsc()
    multiplier = spsolve(system, matrix @ flux)
    correction = np.zeros_like(flux)
    correction[active] = -inverse_energy * (restrict.T @ multiplier)
    return flux + correction, correction


def _areas(edges, axis):
    """返回指定法向的二维公共面面积，切向顺序与原三维数组一致。"""
    return np.multiply.outer(*(np.diff(edge) for direction, edge in enumerate(edges) if direction != axis))


def _outflow_only(edges, regions, velocity):
    """把热出口微小回流面固定为零，再调用原公共面投影恢复质量守恒。"""
    outlet_speed = velocity[0][-1]
    negative = outlet_speed < 0.0
    record = {
        "method": "identity",
        "initial_backflow_faces": int(negative.sum()),
        "initial_backflow_m3_s": float(np.sum(-outlet_speed[negative] * _areas(edges, 0)[negative])),
    }
    if not np.any(negative):
        return velocity, record
    matrix, _, area, distance, _, _, _, _, outlet, active, _ = _incidence(edges, regions == 0)
    original = np.concatenate([v.ravel() for v in velocity]) * area
    flux = original.copy()
    negative = outlet & (flux < 0.0)
    while np.any(negative):
        active[negative] = False
        flux[negative] = 0.0
        flux, _ = _project(matrix, area, distance, active, flux)
        if not np.isfinite(flux).all():
            raise ValueError("热出口单向流约束投影未收敛")
        negative = outlet & (flux < 0.0)
    face_speeds = flux / area
    split = np.cumsum([v.size for v in velocity])[:-1]
    adjusted = tuple(a.reshape(v.shape) for a, v in zip(np.split(face_speeds, split), velocity, strict=True))
    record.update(
        method="zero_backflow_faces_and_conservative_projection",
        constrained_outlet_faces=int(np.count_nonzero(outlet & ~active)),
        max_speed_adjustment_m_s=float(np.max(abs((flux - original) / area))),
    )
    return adjusted, record


def _mass_audit(edges, regions, velocity, cuts=None):
    """独立核验交付的单位体积净流量、外壁泄漏和端面流量。"""
    divergence = np.zeros(regions.shape)
    wall_speed = cut_error = side_flux = 0.0
    for axis, (edge, faces) in enumerate(zip(edges, velocity, strict=True)):
        face_shape = tuple(n + (a == axis) for a, n in enumerate(regions.shape))
        if faces.shape != face_shape or not np.isfinite(faces).all():
            raise ValueError("流动交付所需的 MAC 面速度缺失或数值无效")
        spacing = np.diff(edge).reshape(tuple(-1 if a == axis else 1 for a in range(3)))
        divergence += np.diff(faces, axis=axis) / spacing
        normal_faces = np.moveaxis(faces, axis, 0)
        solid = np.moveaxis(regions != 0, axis, 0)
        wall_speed = max(wall_speed, np.max(abs(normal_faces[1:-1][solid[1:] | solid[:-1]]), initial=0.0))
        boundary = normal_faces[[0, -1]]
        if axis and cuts is not None:
            for pos, sign, suffix in [(0, -1, "_min"), (1, 1, "_max")]:
                target = cuts["xyz"[axis] + suffix][..., axis]
                cut_error = max(cut_error, np.max(abs(boundary[pos] - target)))
                side_flux += sign * np.sum(boundary[pos] * _areas(edges, axis))
        else:
            wall_speed = max(wall_speed, np.max(abs(boundary if axis else boundary[solid[[0, -1]]]), initial=0.0))
    fluid = regions == 0
    volume = np.einsum("i,j,k->ijk", *(np.diff(edge) for edge in edges))
    rms = np.sqrt(np.average(divergence[fluid] ** 2, weights=volume[fluid]))
    maximum = np.max(abs(divergence[fluid]))
    if maximum > 1e-7 or max(wall_speed, cut_error) > 1e-9 or (cuts is None and np.min(velocity[0][-1]) < -1e-9):
        raise ValueError("交付流场违反质量守恒、无穿透边界或热出口流向")
    front, back = np.sum(velocity[0][[0, -1]] * _areas(edges, 0), axis=(1, 2))
    return {
        "divergence_max_s_inv": float(maximum),
        "divergence_rms_s_inv": float(rms),
        "wall_normal_speed_max_m_s": float(wall_speed),
        "inlet_flow_m3_s": float(front),
        "outlet_flow_m3_s": float(back),
        "side_net_outward_m3_s": float(side_flux),
        "cut_normal_error_max_m_s": float(cut_error),
        "net_outward_m3_s": float(side_flux + back - front),
    }


def _project_velocity(grid, region, velocity):
    """最小化面通量校正并在出口剔除局部回流，入口法向速度保持给定值。"""
    matrix, _, area, distance, _, _, _, _, _, active, _ = _incidence(grid.edges, grid.fluid)
    fields = _faces(grid, velocity)
    flat = np.concatenate([part.ravel() for part in fields])
    flux, _ = _project(matrix, area, distance, active, area * flat)
    cuts = np.cumsum([v.size for v in fields])[:-1]
    corrected = tuple(
        part.reshape(old.shape) for part, old in zip(np.split(flux / area, cuts), fields, strict=True)
    )
    corrected[0][0] = fields[0][0]
    if getattr(grid, "cut_velocity", None) is None:
        corrected, outlet = _outflow_only(grid.edges, region, corrected)
    else:
        outlet = {"method": "open_cut_no_clamping",
                  "backflow_faces": int((corrected[0][-1] < 0).sum()),
                  "backflow_m3_s": float(np.sum(np.maximum(-corrected[0][-1], 0.) * _areas(grid.edges, 0)))}
    corrected[0][0] = fields[0][0]
    return _pack(grid, corrected), outlet


def _velocity_change(grid, original, updated):
    """量化由守恒校正引入的自由面和向量格心速度变化。"""
    residual = updated - original
    before = grid.cell_velocity(original)
    delta = grid.cell_velocity(updated) - before
    return {
        "free_face_rms_m_s": float(np.sqrt(np.mean(residual**2))),
        "free_face_max_abs_m_s": float(np.max(np.abs(residual))),
        "center_vector_rms_m_s": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
        "center_relative_l2_change": float(np.linalg.norm(delta) / np.linalg.norm(before)),
    }


def export(case, grid, velocity, pressure):
    """从自由度构建与热网格同位的 SI 速度与静压。"""
    region = np.asarray(case["region"])
    fine = grid
    if case["profile"] in {"pcb1", "pcb2"}:
        parent, outlet, penalty = _legacy_export(case, grid, velocity, pressure)
        fine, fields, pressure = parent
        method = "legacy_parent_projection_and_nested_linear_flux_prolongation"
    else:
        corrected, outlet = _project_velocity(grid, region, velocity)
        fields = _faces(grid, corrected)
        penalty = _velocity_change(grid, velocity, corrected)
        method = "native_nonuniform_conservative_flux_projection"
    centers = np.zeros(region.shape)
    centers[fine.fluid] = pressure * float(case["density"]) + float(case["outlet_pressure"])
    data = dict(zip(("ux", "uy", "uz", "pressure"), (*fields, centers), strict=True))
    evidence = {
        "method": method,
        "pressure_gauge_Pa": float(case["outlet_pressure"]),
        "training_grid": grid.cells.tolist(),
        "output_grid": fine.cells.tolist(),
        "outlet": outlet,
        "conservation_correction": penalty,
        **_mass_audit(fine.edges, region, fields, case.get("cut_velocity")),
    }
    return data, evidence


def _legacy_export(case, grid, velocity, pressure):
    """遵循 12 月 14 日回放流程进行父格投影、保守细分和出口校正。"""
    edges = tuple(np.asarray(case[f"{axis}_edges"], dtype=float) for axis in "xyz")
    region = np.asarray(case["region"])
    parent, parent_outlet = _project_velocity(grid, region[::2, ::2, ::2], velocity)
    fine = OpenPCBMAC(
        edges,
        region,
        grid.central_fraction,
        build_stencils=False,
        inlet_mean=grid.inlet_mean,
        viscosity=grid.viscosity,
        bounds=grid.bounds,
    )
    raw_u, raw_p = prolong(grid, fine, velocity, pressure)
    fine_u, _ = prolong(grid, fine, parent, pressure)
    final_u, child_outlet = _fine_outlet(grid, fine, parent, fine_u)
    return (
        (fine, _faces(fine, final_u), raw_p),
        {"training_grid": parent_outlet, "fine_grid": child_outlet},
        _velocity_change(fine, raw_u, final_u),
    )
