"""由 YAML 生成 PCB 流动与共轭传热 FVM 数据。可脱离项目单独复制本脚本和 YAML。

python generate_data.py --case pcb1 --backend openfoam
python generate_data.py --case pcb2 --backend mac --csv
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from tempfile import TemporaryDirectory
import time
from time import perf_counter, monotonic

import h5py
import numpy as np
from scipy import sparse
from scipy.fft import dct, dctn, idct, idctn
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, bicgstab, splu, spsolve
import yaml

DATA = Path(__file__).resolve().parent

# ── 1. 参数与物理网格 ─────────────────────────────────────


EDGES = tuple(f"{a}_edges" for a in "xyz")
# 仅用于复现已发布物理摘要、核对原归档。与 src/caseio.py 的摘要编码保持一致。
_LEGACY_PROFILES = {"pcb1": "pcb3", "pcb2": "pcb4"}
BC = dict(
    x_min="inlet_temperature",
    x_max="zero_conductive_flux",
    transverse="adiabatic",
    interfaces="ideal_contact",
)


def axes(c):
    return tuple(c[k] for k in EDGES)


def volumes(c):
    return np.einsum("i,j,k->ijk", *(np.diff(a) for a in axes(c)))


def digest(c):
    """物理输入指纹不含路径和可选参考。"""
    h = hashlib.sha256()
    for key in (
        *EDGES,
        "region",
        "conductivity",
        "source",
        "density",
        "dynamic_viscosity",
        "specific_heat",
        "inlet_temperature",
        "inlet_velocity",
        "outlet_pressure",
        "body_force",
        "profile",
        "region_names",
    ):
        value = c.get(key)
        if key == "profile" and isinstance(value, str):
            value = _LEGACY_PROFILES.get(value, value)
        a = np.ascontiguousarray(value)
        if a.dtype.hasobject:
            h.update(repr(value).encode())
        else:
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def validate(c, require_heat=True):
    r = c["region"]
    if r.ndim != 3 or min(r.shape) < 2 or r.dtype.kind not in "iu":
        raise ValueError("grid/region 必须为三维整数区域号，每轴至少两个控制体")
    for a, n in zip(axes(c), r.shape):
        if a.shape != (n + 1,) or not np.isfinite(a).all() or np.any(np.diff(a) <= 0):
            raise ValueError("网格边坐标须有限、严格递增，并与区域数组同序")
    if (
        not isinstance(c["case_id"], str)
        or not re.fullmatch(r"[\w.-]+", c["case_id"])
        or c["case_id"] in (".", "..")
    ):
        raise ValueError("case_id 需为安全的单个目录名")
    if c["profile"] not in ("pcb1", "pcb2", "generic"):
        raise ValueError("未知 profile")
    if c["profile"] != "generic" and r.shape != (80, 80, 48):
        raise ValueError("基准模型使用 80×80×48 物理网格，新工况请选择 generic")
    names = c["region_names"]
    if not isinstance(names, (list, tuple)) or not all(isinstance(s, str) and s.strip() for s in names):
        raise ValueError("region_names 应为按区域编号排列的名称列表")
    if len(set(names)) != len(names) or not np.array_equal(np.unique(r), np.arange(len(names))):
        raise ValueError("区域必须覆盖 0 到 len(region_names)-1，名称不可重复")
    fluid = r == 0
    if not (fluid[0].any() and fluid[-1].any() and label(fluid)[1] == 1):
        raise ValueError("流域必须面连通并贯穿 x 两端，检查孔洞或封闭气腔")
    u = c["inlet_velocity"]
    if u.shape != (*r.shape[1:], 3) or not np.isfinite(u).all() or np.any(u[~fluid[0]]):
        raise ValueError("入口速度须为 [ny,nz,3]，固体上为零")
    if np.einsum("i,j,ij->", np.diff(c["y_edges"]), np.diff(c["z_edges"]), u[..., 0]) <= 0:
        raise ValueError("入口净流量应沿 +x")
    if c["body_force"].shape != (*r.shape, 3) or np.any(c["body_force"]):
        raise ValueError("当前物理模型只支持零体力")
    if not np.isfinite(c["outlet_pressure"]):
        raise ValueError("出口表压须有限")
    pos = [c["density"], c["dynamic_viscosity"]]
    if require_heat:
        if c["inlet_temperature"] is None or c["meta"].get("thermal_bc") != BC:
            raise ValueError("温度求解缺少或不支持热边界，请在 H5 中提供入口温度、绝热外壁和出口零导热通量")
        for key in ("conductivity", "source"):
            v = c[key]
            if v.shape != (len(names),) or not np.isfinite(v).all():
                raise ValueError(f"{key} 必须为每区域一个有限数值")
        pos += [c["inlet_temperature"], c["specific_heat"], *c["conductivity"]]
    if not np.isfinite(pos).all() or min(pos) <= 0:
        raise ValueError("物性和绝对入口温度必须为有限正值")


def _inlet_area_average(axes, mean):
    """精确积分两方向抛物线乘积在原生小面上的平均值。"""
    factors = []
    for edges in axes[1:]:
        normalized = (edges - edges[0]) / np.ptp(edges)
        integral = normalized**2 / 2.0 - normalized**3 / 3.0
        factors.append(np.diff(integral) / np.diff(normalized))
    return 36.0 * mean * np.multiply.outer(*factors)


# 精确保存两套冻结功率和体热源密度，避免重算时的舍入改变基准权重绑定。
_YAML_BASELINES = {
    "pcb1": (
        "e0162212bc87512f9e19cb58d3c0d28b9082d0a877886383397624a3febba96d",
        (0.0, 5.0, 0.5, 1.0, 0.3),
        (0.0, 5494505.494505498, 1098901.0989010995, 2197802.1978022, 164835.1648351648),
        0.9,
    ),
    "pcb2": (
        "4eb2a472cf111faf2e93d8bb254689499e32966b33794a0629f59bd6aaea8cf5",
        (0.0, 0.681, 0.585, 1.265),
        (0.0, 748351.6483516481, 857142.857142857, 2780219.7802197793),
        0.95,
    ),
}


def _yaml_positive_integer(value, label, minimum=1):
    """拒绝小数、布尔值及不足的网格或迭代数。"""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} 必须是大于等于 {minimum} 的整数")
    return value


def _yaml_bounds(value, label):
    """验证 SI 坐标下的三维长方体上下边界。"""
    bounds = np.asarray(value, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError(f"{label} 需要严格递增的 [下界 xyz, 上界 xyz] 米制坐标")
    return bounds


def _yaml_axes(outer, counts, subdivision, bodies):
    """在均匀初始网格上补入实体表面，同时保留原基准的逐段细化坐标。"""
    edges = []
    fractions = np.arange(subdivision) / subdivision
    for axis, (lower, upper, count) in enumerate(zip(*outer, counts, strict=True)):
        parent = np.linspace(lower, upper, count + 1)
        sub = parent[:-1, None] + np.diff(parent)[:, None] * fractions
        edge = np.r_[sub.ravel(), parent[-1]]
        tolerance = 8.0 * np.finfo(float).eps * max(abs(lower), abs(upper), upper - lower)
        for plane in np.unique(bodies[:, :, axis]):
            index = np.searchsorted(edge, plane)
            adjacent = edge[max(0, index - 1) : min(len(edge), index + 1)]
            if np.min(np.abs(adjacent - plane)) > tolerance:
                edge = np.insert(edge, index, plane)
        if np.any(np.diff(edge) <= 0.0):
            raise ValueError("网格边坐标未严格递增，请检查尺度与细分设置")
        edges.append(edge)
    return edges


def _yaml_use_registered(case, powers):
    """仅在物理输入逐项等同归档时，恢复高精度体源和登记 profile。"""
    baseline = _YAML_BASELINES.get(case["case_id"])
    if baseline is None:
        return False
    fingerprint, old_powers, old_sources, _ = baseline
    sources = case["source"]
    if len(powers) != len(old_powers) or any(
        actual != (old_p if has_power else old_q)
        for (has_power, actual), old_p, old_q in zip(powers, old_powers, old_sources, strict=True)
    ):
        return False
    frozen = dict(case, profile=case["case_id"], source=np.array((0.0, *old_sources)))
    if digest(frozen) != fingerprint:
        return False
    if not np.allclose(sources, frozen["source"], rtol=2e-13, atol=0.0):
        raise RuntimeError("基准功率与历史热源的物理体积不相符")
    case.update(frozen)
    return True


def build_case(name="pcb1", config=None):
    """读取完整 YAML，构造用于 OpenFOAM、MAC、温度和导出的共享物理字典。"""
    if config is None and name not in _YAML_BASELINES:
        raise ValueError("新算例请提供 YAML 路径")
    path = Path(config) if config is not None else DATA / name / "parameters.yaml"
    params = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(params, dict):
        raise ValueError("算例 YAML 必须包含参数映射")
    required = {
        "outer_bounds_m",
        "base_shape",
        "mean_inlet_velocity_m_s",
        "density_kg_m3",
        "dynamic_viscosity_Pa_s",
        "specific_heat_J_kgK",
        "fluid_conductivity_W_m_K",
        "inlet_temperature_K",
        "geometry",
    }
    if missing := required - params.keys():
        raise ValueError(f"YAML 缺少必填参数 {sorted(missing)}")
    case_id = params.get("case_id", name)
    if not isinstance(case_id, str):
        raise ValueError("case_id 必须为字符串")
    # Windows 目录名默认不区分大小写，避免误用同名基准权重。
    if case_id.endswith("."):
        raise ValueError("case_id 不能以点结尾")
    if case_id.casefold() in _YAML_BASELINES:
        case_id = case_id.casefold()
    outer = _yaml_bounds(params["outer_bounds_m"], "outer_bounds_m")
    base = params["base_shape"]
    if not isinstance(base, (list, tuple)) or len(base) != 3:
        raise ValueError("base_shape 必须给出 x、y、z 三轴的网格数")
    counts = [_yaml_positive_integer(value, "base_shape") for value in base]
    subdivision = _yaml_positive_integer(params.get("subdivision", 1), "subdivision")
    if min(n * subdivision for n in counts) < 2:
        raise ValueError("细分后三轴至少各有两个控制体")
    rows = params.get("geometry", [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("geometry 必须为实体参数列表")
    geometry = [dict(row) for row in rows]
    for i, row in enumerate(geometry):
        if missing := {"name", "bounds_m", "conductivity_W_m_K"} - row.keys():
            raise ValueError(f"geometry[{i}] 缺少参数 {sorted(missing)}")
    names = ["fluid", *(row["name"] for row in geometry)]
    if not all(isinstance(item, str) and item.strip() for item in names) or len(set(names)) != len(names):
        raise ValueError("流体、板和各器件名称必须非空且唯一")
    bodies = np.asarray([_yaml_bounds(row["bounds_m"], row["name"]) for row in geometry]).reshape(-1, 2, 3)
    if np.any(bodies[:, 0] < outer[0]) or np.any(bodies[:, 1] > outer[1]):
        raise ValueError("实体超出风道外域")
    if np.any(bodies[:, 0, 0] == outer[0, 0]) or np.any(bodies[:, 1, 0] == outer[1, 0]):
        raise ValueError("x 最小面入口与 x 最大面出口必须全开，实体可以接触横向外壁")
    edges = _yaml_axes(outer, counts, subdivision, bodies)
    shape = tuple(len(edge) - 1 for edge in edges)
    region = np.zeros(shape, dtype=np.int16 if len(names) <= 32768 else np.int32)
    for index, bounds in enumerate(bodies, start=1):
        low, high = (
            tuple(int(np.argmin(np.abs(edge - value))) for edge, value in zip(edges, corner, strict=True))
            for corner in bounds
        )
        block = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
        if any(a >= b for a, b in zip(low, high, strict=True)):
            raise ValueError(f"{names[index]} 在当前网格尺度下没有正体积")
        if np.any(region[block]):
            raise ValueError(f"{names[index]} 与先前实体重叠")
        region[block] = index
    if np.any(region[[0, -1]]):
        raise ValueError("自动对齐后的 x 入口与出口必须全开")

    mean = float(params["mean_inlet_velocity_m_s"])
    if not np.isfinite(mean) or mean <= 0.0:
        raise ValueError("mean_inlet_velocity_m_s 必须是有限正值")
    inlet = np.zeros((*shape[1:], 3))
    inlet[..., 0] = _inlet_area_average(edges, mean)
    foam = params.get("openfoam", {})
    if not isinstance(foam, dict):
        raise ValueError("openfoam 必须为求解参数映射")
    if unknown := foam.keys() - {"linear_fraction", "max_iterations"}:
        raise ValueError(f"openfoam 选项未识别 {sorted(unknown)}")
    default_linear = _YAML_BASELINES[case_id][3] if case_id in _YAML_BASELINES else 0.9
    linear = float(foam.get("linear_fraction", default_linear))
    if not np.isfinite(linear) or not 0.0 <= linear <= 1.0:
        raise ValueError("openfoam.linear_fraction 必须在 [0, 1] 内")
    iterations = _yaml_positive_integer(foam.get("max_iterations", 3000), "openfoam.max_iterations")

    case = dict(
        case_id=case_id,
        profile="generic",
        region=region,
        region_names=names,
        fluid_mask=region == 0,
        x_edges=edges[0],
        y_edges=edges[1],
        z_edges=edges[2],
        inlet_velocity=inlet,
        outlet_pressure=0.0,
        body_force=np.zeros((*shape, 3)),
        conductivity=np.array(
            [params["fluid_conductivity_W_m_K"], *(row["conductivity_W_m_K"] for row in geometry)],
            dtype=float,
        ),
        density=float(params["density_kg_m3"]),
        dynamic_viscosity=float(params["dynamic_viscosity_Pa_s"]),
        specific_heat=float(params["specific_heat_J_kgK"]),
        inlet_temperature=float(params["inlet_temperature_K"]),
    )
    volume = volumes(case)
    region_volumes = [float(volume[region == i].sum()) for i in range(len(names))]
    powers, sources = [], [0.0]
    for row, vol in zip(geometry, region_volumes[1:], strict=True):
        if "power_W" in row:
            specified = float(row["power_W"])
            powers.append((True, specified))
            sources.append(specified / vol)
        elif "source_W_m3" in row:
            specified = float(row["source_W_m3"])
            powers.append((False, specified))
            sources.append(specified)
        else:
            raise ValueError(f"{row['name']} 需要 power_W 或 source_W_m3")
    case["source"] = np.asarray(sources)
    registered = _yaml_use_registered(case, powers)
    case["fingerprint"] = digest(case)
    if not registered and case_id in _YAML_BASELINES:
        case["case_id"] = f"{case_id}-custom-{case['fingerprint'][:12]}"

    for i, (row, (has_power, specified)) in enumerate(zip(geometry, powers, strict=True), start=1):
        source = float(case["source"][i])
        row.update(
            source_W_m3=source,
            power_W=specified if has_power else source * region_volumes[i],
            material_volume_m3=region_volumes[i],
        )
    params.update(
        mean_inlet_velocity_m_s=mean,
        density_kg_m3=case["density"],
        dynamic_viscosity_Pa_s=case["dynamic_viscosity"],
        specific_heat_J_kgK=case["specific_heat"],
        inlet_temperature_K=case["inlet_temperature"],
    )
    case["meta"] = dict(
        params,
        geometry=geometry,
        case_id=case["case_id"],
        profile=case["profile"],
        region_names=names,
        case=params.get("case", case["case_id"]) if registered else case["case_id"],
        thermal_bc=BC.copy(),
        body_force_model="zero",
        body_force_units="N/m^3",
        mesh_role="h2" if registered else "configured",
        grid_subdivision_of_registered_base=subdivision,
        region_volumes_m3=region_volumes,
        linear_convection_fraction=linear,
        max_steady_iterations=iterations,
        boundary_conditions={
            "inlet": "double-parabolic prescribed axial velocity",
            "walls": "outer transverse and fluid-solid no slip",
            "outlet": "p=0 static pressure and zero normal velocity gradient",
        },
        pressure_gauge="zero static pressure at outlet x_max",
        flow_heat_coupling="steady constant properties; frozen velocity; no buoyancy",
    )
    validate(case, True)
    for i, body in enumerate(geometry, 1):
        watts = float(np.sum(volume[region == i] * case["source"][i]))
        if not np.isclose(watts, body["power_W"], rtol=1e-12, atol=1e-13):
            raise ValueError(f"{body['name']} 体源积分与功率不一致")
    return case


# ── 2. OpenFOAM v1906 网格、字典和守恒面通量 ──────────────────


PATCHES = ("inlet", "outlet", "walls")
_CASES = {"pcb1": 0.90, "pcb2": 0.95}
_MEAN_INLET = {"pcb1": 0.12, "pcb2": 0.11737}
_ITERATIONS = 3000


@dataclass(frozen=True)
class PolyMesh:
    """保存按 OpenFOAM 约定排序的流体六面体网格与区域计数。"""

    points: np.ndarray
    faces: np.ndarray
    owner: np.ndarray
    neighbour: np.ndarray
    patches: dict[str, int]
    cell_volume: np.ndarray
    axis: np.ndarray
    face_index: np.ndarray
    sign: np.ndarray


def _polymesh(axes, region):
    """构造只含流体的六面体，内部面法向总由较小 owner 指向 neighbour。"""
    fluid = region == 0
    cell_map = np.full(region.shape, -1, dtype=np.int32)
    cell_map[fluid] = np.arange(np.count_nonzero(fluid), dtype=np.int32)
    node_shape = tuple(n + 1 for n in region.shape)
    components = {"internal": [], **{name: [] for name in PATCHES}}
    for axis in range(3):
        lower = np.pad(cell_map, [(1, 0) if d == axis else (0, 0) for d in range(3)], constant_values=-1)
        upper = np.pad(cell_map, [(0, 1) if d == axis else (0, 0) for d in range(3)], constant_values=-1)
        ids = np.argwhere((lower >= 0) | (upper >= 0))
        lo, hi = lower[tuple(ids.T)], upper[tuple(ids.T)]
        stride = np.asarray((node_shape[1] * node_shape[2], node_shape[2], 1))
        base = ids @ stride
        b, c = stride[(axis + 1) % 3], stride[(axis + 2) % 3]
        faces = np.column_stack((base, base + b, base + b + c, base + c))
        faces[lo < 0] = faces[lo < 0, ::-1]
        owner = np.where(lo >= 0, lo, hi)
        internal = (lo >= 0) & (hi >= 0)
        inlet = (axis == 0) & (ids[:, 0] == 0)
        outlet = (axis == 0) & (ids[:, 0] == region.shape[0])
        masks = {
            "internal": internal,
            "inlet": inlet,
            "outlet": outlet,
            "walls": ~(internal | inlet | outlet),
        }
        index = np.ravel_multi_index(tuple(ids.T), lower.shape)
        direction = np.where(lo >= 0, 1, -1).astype(np.int8)
        for name, mask in masks.items():
            components[name].append(
                (
                    faces[mask],
                    owner[mask],
                    hi[mask],
                    np.full(mask.sum(), axis, np.int8),
                    index[mask],
                    direction[mask],
                )
            )
    merged = {
        name: tuple(np.concatenate(entry) for entry in zip(*parts, strict=True))
        for name, parts in components.items()
    }
    faces, owner, neighbour, axis, index, direction = merged["internal"]
    rank = np.lexsort((neighbour, owner))
    owner = np.concatenate((owner[rank], *(merged[name][1] for name in PATCHES)))
    faces = np.concatenate((faces[rank], *(merged[name][0] for name in PATCHES)))
    axis = np.concatenate((axis[rank], *(merged[name][3] for name in PATCHES)))
    index = np.concatenate((index[rank], *(merged[name][4] for name in PATCHES)))
    direction = np.concatenate((direction[rank], *(merged[name][5] for name in PATCHES)))
    neighbour = neighbour[rank]
    nodes = np.unique(faces)
    compact = np.full(np.prod(node_shape), -1, dtype=np.int32)
    compact[nodes] = np.arange(len(nodes), dtype=np.int32)
    points = np.column_stack(
        [edges[ids] for edges, ids in zip(axes, np.unravel_index(nodes, node_shape), strict=True)]
    )
    cell_volume = np.einsum("i,j,k->ijk", *(np.diff(axis) for axis in axes))[fluid]
    return PolyMesh(
        points,
        compact[faces],
        owner,
        neighbour,
        {name: len(merged[name][0]) for name in PATCHES},
        cell_volume,
        axis,
        index,
        direction,
    )


def _geometry_audit(mesh, axes, mean):
    """独立验证面朝向、单元闭合、流体体积和给定入口面平均流量。"""
    n_cells, n_internal = len(mesh.cell_volume), len(mesh.neighbour)
    if (
        np.any(mesh.owner[:n_internal] >= mesh.neighbour)
        or np.any(np.diff(mesh.owner[:n_internal]) < 0)
        or len(mesh.faces) != n_internal + sum(mesh.patches.values())
    ):
        raise ValueError("owner、neighbour 和边界面顺序不符合 polyMesh")
    incidence = np.bincount(mesh.owner, minlength=n_cells) + np.bincount(mesh.neighbour, minlength=n_cells)
    if not np.all(incidence == 6):
        raise ValueError("每个原生流体六面体须有六个面")
    closed = np.zeros((n_cells, 3))
    computed_volume = np.zeros(n_cells)
    areas = np.zeros(len(mesh.faces))
    for lo in range(0, len(mesh.faces), 32768):
        hi = min(lo + 32768, len(mesh.faces))
        nodes = mesh.points[mesh.faces[lo:hi]]
        normal_area = np.cross(nodes[:, 1] - nodes[:, 0], nodes[:, 3] - nodes[:, 0])
        center = nodes.mean(axis=1)
        flux = np.einsum("ij,ij->i", center, normal_area) / 3.0
        areas[lo:hi] = np.linalg.norm(normal_area, axis=1)
        np.add.at(closed, mesh.owner[lo:hi], normal_area)
        np.add.at(computed_volume, mesh.owner[lo:hi], flux)
        shared = max(0, min(hi, n_internal) - lo)
        np.add.at(closed, mesh.neighbour[lo : lo + shared], -normal_area[:shared])
        np.add.at(computed_volume, mesh.neighbour[lo : lo + shared], -flux[:shared])
    if (
        not np.allclose(computed_volume, mesh.cell_volume, rtol=1e-10, atol=1e-20)
        or np.max(np.abs(closed)) > 1e-13
        or np.any(areas <= 0.0)
    ):
        raise ValueError("有向体积或面积向量未复现正式流体几何")
    n_inlet = mesh.patches["inlet"]
    inlet = slice(n_internal, n_internal + n_inlet)
    yz = mesh.points[mesh.faces[inlet]].mean(axis=1)[:, 1:]
    coordinates = [0.5 * (axis[1:] + axis[:-1]) for axis in axes[1:]]
    expected_yz = np.stack(np.meshgrid(*coordinates, indexing="ij"), axis=-1).reshape(-1, 2)
    velocity = _inlet_area_average(axes, mean).ravel()
    if len(velocity) != n_inlet or not np.allclose(yz, expected_yz, rtol=0.0, atol=1e-14):
        raise ValueError("入口面顺序或面积平均剖面与原坐标不一致")
    flow = float(areas[inlet] @ velocity)
    nominal = float(mean * np.ptp(axes[1]) * np.ptp(axes[2]))
    if not np.isclose(flow, nominal, rtol=2e-13, atol=0.0):
        raise ValueError("入口积分流量与原物理均速不一致")
    return velocity, {
        "fluid_cells": n_cells,
        "points": len(mesh.points),
        "faces": len(mesh.faces),
        "internal_faces": n_internal,
        "boundary_faces": mesh.patches,
        "fluid_volume_m3": float(mesh.cell_volume.sum()),
        "max_cell_volume_relative_discrepancy": float(
            np.max(np.abs(computed_volume / mesh.cell_volume - 1.0))
        ),
        "max_cell_area_closure_m2": float(np.max(np.linalg.norm(closed, axis=1))),
        "inlet_volume_flow_m3_s": flow,
        "nominal_inlet_volume_flow_m3_s": nominal,
    }


def _header(kind, name, location):
    """生成两系 OpenFOAM 均可读的 ASCII 字典头。"""
    return (
        f"FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {kind};\n"
        f'    location "{location}";\n    object {name};\n}}\n\n'
    )


def _write_text(path, kind, body):
    """以 ASCII 写出带类型和目录声明的 OpenFOAM 文件。"""
    path.write_text(_header(kind, path.name, path.parent.name) + body, encoding="ascii", newline="\n")


def _write_mesh(folder, mesh):
    """按面顺序写标准 polyMesh 网格与连续边界区间。"""
    folder.mkdir()
    location = "constant/polyMesh"
    for kind, name, values, fmt in (
        ("vectorField", "points", mesh.points, "(%.17g %.17g %.17g)"),
        ("faceList", "faces", mesh.faces, "4(%d %d %d %d)"),
        ("labelList", "owner", mesh.owner, "%d"),
        ("labelList", "neighbour", mesh.neighbour, "%d"),
    ):
        with (folder / name).open("w", encoding="ascii", newline="\n") as out:
            out.write(_header(kind, name, location) + f"{len(values)}\n(\n")
            np.savetxt(out, values, fmt=fmt)
            out.write(")\n")
    start = len(mesh.neighbour)
    with (folder / "boundary").open("w", encoding="ascii", newline="\n") as out:
        out.write(_header("polyBoundaryMesh", "boundary", location) + f"{len(PATCHES)}\n(\n")
        for name, count in mesh.patches.items():
            kind = "wall" if name == "walls" else "patch"
            out.write(f"{name}\n{{\n    type {kind};\n    nFaces {count};\n    startFace {start};\n}}\n")
            start += count
        out.write(")\n")


def _write_fields(folder, driven, mean):
    """施加面平均入口、零静压出口与壁面无滑移；压力以 p/ρ 储存。"""
    with (folder / "U").open("w", encoding="ascii", newline="\n") as out:
        out.write(
            _header("volVectorField", "U", "0")
            + (
                f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform ({mean:.17g} 0 0);\n"
                "boundaryField\n{\n    inlet\n    {\n        type fixedValue;\n"
                f"        value nonuniform List<vector>\n        {len(driven)}\n        (\n"
            )
        )
        np.savetxt(out, driven, fmt="            (%.17g 0 0)")
        out.write("        );\n    }\n    outlet { type zeroGradient; }\n    walls { type noSlip; }\n}\n")
    _write_text(
        folder / "p",
        "volScalarField",
        """dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    walls { type zeroGradient; }
}
""",
    )


def _dictionaries(root, physics):
    """写 OpenFOAM v1906 物性、层流模型和原稳态 SIMPLE 字典。"""
    constant, system = root / "constant", root / "system"
    nu = physics["kinematic_viscosity_m2_s"]
    centered = physics["linear_convection_fraction"]
    _write_text(
        constant / "transportProperties",
        "dictionary",
        f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu:.17g};\n",
    )
    _write_text(constant / "turbulenceProperties", "dictionary", "simulationType laminar;\n")
    _write_text(
        system / "controlDict",
        "dictionary",
        f"""application simpleFoam;
startFrom latestTime;
startTime 0;
stopAt endTime;
endTime {physics["max_steady_iterations"]};
deltaT 1;
writeControl timeStep;
writeInterval 100;
purgeWrite 0;
writeFormat binary;
writePrecision 14;
writeCompression off;
timeFormat general;
timePrecision 7;
runTimeModifiable yes;
""",
    )
    _write_text(
        system / "fvSchemes",
        "dictionary",
        f"""ddtSchemes {{ default steadyState; }}
gradSchemes {{ default Gauss linear; }}
divSchemes
{{
    default none;
    div(phi,U) bounded Gauss fixedBlended {centered!r} linear upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear orthogonal; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default orthogonal; }}
fluxRequired {{ default no; p; }}
""",
    )
    _write_text(
        system / "fvSolution",
        "dictionary",
        """solvers
{
    p
    {
        solver GAMG;
        smoother GaussSeidel;
        tolerance 1e-10;
        relTol 0.02;
    }
    U
    {
        solver smoothSolver;
        smoother symGaussSeidel;
        tolerance 1e-9;
        relTol 0.05;
    }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent yes;
    residualControl
    {
        p 1e-8;
        U 1e-8;
    }
}
relaxationFactors
{
    fields { p 0.3; }
    equations { U 0.7; }
}
""",
    )
    _write_text(
        system / "decomposeParDict",
        "dictionary",
        """numberOfSubdomains 4;
method simple;
simpleCoeffs { n (4 1 1); delta 0.001; }
distributed no;
roots ();
""",
    )


def _mesh_digest(axes, region):
    """封存实际轴边界和完整材料编号的固定字节序摘要。"""
    digest = hashlib.sha256()
    for axis in axes:
        digest.update(axis.astype("<f8", copy=False).tobytes())
    digest.update(region.astype("<i4", copy=False).tobytes())
    return digest.hexdigest()


_FIELDS = {
    "U": (b"volVectorField", b"vector", 3, (0, 1, -1, 0, 0, 0, 0)),
    "p": (b"volScalarField", b"scalar", 1, (0, 2, -2, 0, 0, 0, 0)),
    "phi": (b"surfaceScalarField", b"scalar", 1, (0, 3, -1, 0, 0, 0, 0)),
}
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_CONVERGED = re.compile(r"(?m)^\s*SIMPLE solution converged in (" + _NUMBER + r") iterations\s*$")
_TIME = re.compile(r"(?m)^Time\s*=\s*(" + _NUMBER + r")[ \t\r]*$")
_CONTINUITY = re.compile(
    r"time step continuity errors\s*:\s*sum local\s*=\s*("
    + _NUMBER
    + r"),\s*global\s*=\s*("
    + _NUMBER
    + r"),\s*cumulative\s*=\s*("
    + _NUMBER
    + r")"
)
_PATCH_FLUX_LIMIT = 1.0e-6
_MAX_NATIVE_DIVERGENCE = 2.0e-5


def _sha(data):
    """对已读取的原始字节计算 SHA-256。"""
    return hashlib.sha256(data).hexdigest()


def _numbers(body, count):
    """解析有限的 OpenFOAM ASCII 数字列表。"""
    body = body.replace(b"(", b" ").replace(b")", b" ")
    if not re.fullmatch(rb"[\d.eE+\-\s]*", body):
        raise ValueError("OpenFOAM 列表具有无效 ASCII 数字")
    values = np.fromstring(body.decode("ascii"), sep=" ")
    if len(values) != count or not np.isfinite(values).all():
        raise ValueError("OpenFOAM 列表元素数量或有限性不符合字段声明")
    return values


def _value(data, start, count, kind, components, dtype):
    """按原生类型和已知宽度读取单个 uniform 或 nonuniform 值。"""
    uniform = re.compile(rb"\s*uniform\s+([^;]+);")
    if token := uniform.match(data, start):
        payload = token[1].strip()
        vector = payload.startswith(b"(") and payload.endswith(b")")
        if vector != (components == 3):
            raise ValueError("OpenFOAM uniform 字段形状不符")
        values = _numbers(payload, components)
        return (
            np.full(count, values[0])
            if components == 1
            else np.broadcast_to(values, (count, components)).copy()
        ), token.end()
    pattern = rb"\s*nonuniform\s+List<" + kind + rb">\s+(\d+)\s*\("
    token = re.compile(pattern).match(data, start)
    if token is None or int(token[1]) != count:
        raise ValueError(f"OpenFOAM nonuniform {kind.decode()} 元素与网格计数 {count} 不符")
    first = token.end()
    scalar_count = count * components
    if dtype is None:
        end = re.compile(rb"\)\s*;").search(data, first)
        if end is None:
            raise ValueError("OpenFOAM ASCII 列表未正确闭合")
        values = _numbers(data[first : end.start()], scalar_count)
    else:
        # v1906 为 '(' 后直接接原始块。只按预定字节数定位闭合符，保留可能等同空白符的载荷字节。
        offsets = (
            (0, 2) if data.startswith(b"\r\n", first) else (0, 1) if data.startswith(b"\n", first) else (0,)
        )
        close = re.compile(rb"[\r\n \t]*\)[\r\n \t]*;")
        for offset in offsets:
            begin = first + offset
            end = close.match(data, begin + scalar_count * dtype.itemsize)
            if end is not None:
                values = np.frombuffer(data, dtype=dtype, count=scalar_count, offset=begin).astype(np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("OpenFOAM binary 列表存在非有限值")
                break
        else:
            raise ValueError("OpenFOAM binary 原始块未以声明字节宽度闭合")
    return values.reshape(count, components) if components > 1 else values, end.end()


def _field(data, name, count, patches=None, *, time=None):
    """校验 OpenFOAM 字段类型和单位，并读取适用的边界数值。"""
    expected_class, kind, components, dimensions = _FIELDS[name]
    header = re.search(rb"FoamFile\s*\{([^}]+)\}", data[:4096])
    if header is None:
        raise ValueError(f"{name} 的 FoamFile 头缺失")
    header_items = dict(re.findall(rb"(\w+)\s+(\"[^\"]*\"|[^;]+)\s*;", header[1]))
    metadata = {k: v.strip().strip(b'"') for k, v in header_items.items()}
    if metadata.get(b"class") != expected_class or metadata.get(b"object") != name.encode("ascii"):
        raise ValueError(f"{name} 的 FoamFile 类型或对象名不符")
    if time is not None and metadata.get(b"location") != time.encode("ascii"):
        raise ValueError(f"{name} 的 FoamFile location 与封存末步 {time} 不符")
    format_name = metadata.get(b"format")
    dtype = None
    if format_name == b"binary":
        arch = re.fullmatch(rb"(LSB|MSB);label=(?:32|64);scalar=(32|64)", metadata.get(b"arch", b""))
        if arch is None:
            raise ValueError(f"{name} 的二进制字节序或精度声明缺失或不受支持")
        dtype = np.dtype(("<" if arch[1] == b"LSB" else ">") + ("f8" if arch[2] == b"64" else "f4"))
    elif format_name != b"ascii":
        raise ValueError(f"{name} 未声明可读的 OpenFOAM 字段编码")
    units = re.search(rb"dimensions\s+\[([^]]+)\]\s*;", data[header.end() : header.end() + 1024])
    if units is None or tuple(_numbers(units[1], 7)) != dimensions:
        raise ValueError(f"{name} 的物理量纲与当前参考工况不符")
    internal = re.compile(rb"(?m)^\s*internalField\s+").search(data, header.end())
    if internal is None:
        raise ValueError(f"{name} 未写入内场")
    values, end = _value(data, internal.end(), count, kind, components, dtype)
    boundary = {}
    if patches is None:
        return values, boundary
    block = re.compile(rb"\s*boundaryField\s*\{").match(data, end)
    if block is None:
        raise ValueError(f"{name} 的边界块缺失")
    # 逐块推进，避免在上一边界二进制载荷中搜索下一面片。
    offset = block.end()
    for _ in patches:
        patch = re.compile(rb"\s*([\w-]+)\s*\{").match(data, offset)
        if patch is None or (actual := patch[1].decode("ascii")) not in patches or actual in boundary:
            raise ValueError(f"{name} 的面片标签无效，期望标签为 {list(patches)}")
        token = re.compile(rb"[^{}]*?\bvalue\s+").match(data, patch.end())
        if token is None:
            raise ValueError(f"{name} 的 {actual} 面片未写入实际通量")
        boundary[actual], end = _value(data, token.end(), patches[actual], kind, components, dtype)
        next_patch = re.compile(rb"\s*\}").match(data, end)
        if next_patch is None:
            raise ValueError(f"{name} 的 {actual} 面片未闭合")
        offset = next_patch.end()
    if re.compile(rb"\s*\}").match(data, offset) is None:
        raise ValueError(f"{name} 的面片集合与封存网格不一致")
    return values, boundary


def _archive(run):
    """读取封存完成状态、原生字段和文件校验清单。"""
    official = run / "fields"
    status_raw = (run / "status.json").read_bytes()
    status = json.loads(status_raw)
    if status.get("state") != "complete" or status.get("exit_code") != 0:
        raise ValueError(f"{run} 未提供成功退出的参考任务完成状态")
    payload = {name: (official / name).read_bytes() for name in (*_FIELDS, "time.txt")}
    hashes = {name: _sha(data) for name, data in payload.items()}
    checksums = (official / "sha256.txt").read_bytes()
    entries = [
        re.fullmatch(r"([0-9a-f]{64})\s+\*?([A-Za-z0-9.]+)", row)
        for row in checksums.decode("ascii").splitlines()
        if row.strip()
    ]
    if any(entry is None for entry in entries) or len(entries) != len(payload):
        raise ValueError(f"{run} 字段校验清单不完整")
    if {entry[2]: entry[1] for entry in entries} != hashes:
        raise ValueError(f"{run} 封存文件字节 SHA 不符")
    time = payload.pop("time.txt").decode("ascii").strip()
    if re.fullmatch(_NUMBER, time) is None or not np.isfinite(float(time)) or float(time) <= 0.0:
        raise ValueError(f"{run} 没有正的有限原生迭代时间")
    log_path = run / "log.simpleFoam"
    log = log_path.read_bytes()
    return (
        payload,
        time,
        log.decode("utf-8", errors="replace"),
        {
            "field_sha256": hashes,
            "fields_manifest_sha256": _sha(checksums),
            "status_sha256": _sha(status_raw),
            "solver_log_sha256": _sha(log),
            "solver_log": log_path.name,
            "archive_fields": official.name,
            "status": status,
        },
    )


def _solver_evidence(log, time, max_iterations):
    """要求实际出现且与输出迭代匹配的 v1906 终态收敛回执。"""
    times, markers = list(_TIME.finditer(log)), list(_CONVERGED.finditer(log))
    last_time = times[-1] if times else None
    last_marker = markers[-1] if markers else None
    release = re.findall(r"(?m)^Build\s*:\s*[^\r\n]*", log)
    v1906 = bool(release and re.search(r"\bv?1906\b", release[-1], re.IGNORECASE))
    v1906 = v1906 or bool(re.search(r"(?m)^\s*\|\s*\\\\.*(?:Version:\s*v?1906\b)", log, re.IGNORECASE))
    tail = log[last_marker.end() :] if last_marker else ""
    terminal = bool(
        re.search(r"(?m)^End[ \t\r]*$", tail)
        and not re.search(r"FOAM FATAL|Segmentation fault|MPI_ABORT", tail, re.IGNORECASE)
    )
    matching = bool(
        last_time
        and last_marker
        and last_time.start() < last_marker.start()
        and float(last_time[1]) == float(last_marker[1]) == float(time) <= max_iterations
    )
    step = log[last_time.end() : last_marker.start()] if matching else ""
    history = list(_CONTINUITY.finditer(step))
    continuity = (
        dict(zip(("sum_local", "global", "cumulative"), map(float, history[-1].groups()), strict=True))
        if history
        else None
    )
    if continuity is not None and not np.isfinite(list(continuity.values())).all():
        continuity = None
    return {
        "final_iteration": float(time),
        "openfoam_v1906_log": v1906,
        "matching_logged_time": matching,
        "normal_solver_end": terminal,
        "final_log_continuity": continuity,
        "passes": bool(v1906 and matching and terminal and continuity is not None),
    }


def _native_flux(internal, boundary, mesh, expected_inlet):
    """从计算输出的原生面通量重算逐体元守恒与进出流量。"""
    volume = mesh.cell_volume
    all_flux = np.concatenate((internal, *(boundary[name] for name in PATCHES)))
    owner_flux = np.bincount(mesh.owner, weights=all_flux, minlength=len(volume))
    neighbour_flux = np.bincount(mesh.neighbour, weights=internal, minlength=len(volume))
    div = (owner_flux - neighbour_flux) / volume
    inlet, outlet, wall = (float(np.sum(boundary[name])) for name in PATCHES)
    wall_leak = float(np.sum(np.abs(boundary["walls"])))
    imposed_flux_error = abs(inlet + expected_inlet) / expected_inlet
    balance_error = abs(inlet + outlet + wall) / expected_inlet
    wall_flux_error = wall_leak / expected_inlet
    max_div = float(np.max(np.abs(div)))
    return {
        "inlet_outward_flux_m3_s": inlet,
        "outlet_outward_flux_m3_s": outlet,
        "walls_net_outward_flux_m3_s": wall,
        "walls_absolute_flux_m3_s": wall_leak,
        "expected_inlet_flow_m3_s": expected_inlet,
        "relative_inlet_flux_error": imposed_flux_error,
        "relative_net_boundary_imbalance": balance_error,
        "relative_absolute_wall_leakage": wall_flux_error,
        "divergence_max_abs_s-1": max_div,
        "divergence_volume_weighted_abs_s-1": float(np.dot(np.abs(div), volume) / volume.sum()),
        "divergence_volume_weighted_rms_s-1": float(np.sqrt(np.dot(div**2, volume) / volume.sum())),
        "divergence_volume_weighted_signed_s-1": float(np.dot(div, volume) / volume.sum()),
        "passes": bool(
            inlet < 0.0 < outlet
            and max(imposed_flux_error, balance_error, wall_flux_error) < _PATCH_FLUX_LIMIT
            and max_div < _MAX_NATIVE_DIVERGENCE
        ),
    }


_DECK_FILES = (
    "0/U",
    "0/p",
    "constant/transportProperties",
    "constant/turbulenceProperties",
    *(f"constant/polyMesh/{item}" for item in ("points", "faces", "boundary", "owner", "neighbour")),
    *(f"system/{item}" for item in ("controlDict", "fvSchemes", "fvSolution", "decomposeParDict")),
)


def _physics(case):
    """提取YAML 给定入口、几何和 SI 常物性。"""
    profile = case["profile"]
    meta = case.get("meta", {})
    linear = float(meta.get("linear_convection_fraction", _CASES.get(profile, 0.9)))
    iterations = int(meta.get("max_steady_iterations", _ITERATIONS))
    if not 0 <= linear <= 1 or iterations < 1:
        raise ValueError("OpenFOAM 参数无效")
    axes = tuple(np.asarray(case[f"{axis}_edges"], dtype=float) for axis in "xyz")
    region = np.asarray(case["region"])
    if (
        region.ndim != 3
        or not np.issubdtype(region.dtype, np.integer)
        or np.any(region < 0)
        or any(
            len(edge) != n + 1
            or edge.ndim != 1
            or not np.isfinite(edge).all()
            or np.any(np.diff(edge) <= 0.0)
            for edge, n in zip(axes, region.shape, strict=True)
        )
        or np.any(region[[0, -1]] != 0)
    ):
        raise ValueError("需要有效的正交流体网格及完整 x 两端开口")
    density, viscosity = float(case["density"]), float(case["dynamic_viscosity"])
    if not np.isfinite([density, viscosity]).all() or min(density, viscosity) <= 0.0:
        raise ValueError("密度和动力黏度须为正的有限值")
    force = np.asarray(case["body_force"])
    if (
        case["outlet_pressure"] != 0.0
        or case.get("cut_velocity")
        or "outlet_profile" in case
        or force.shape != (*region.shape, 3)
        or np.any(force != 0.0)
    ):
        raise ValueError("原算例采用单个入口、零静压出口、静止外壁和零体力")
    inlet = np.asarray(case["inlet_velocity"])
    mean = float(meta.get("mean_inlet_velocity_m_s", _MEAN_INLET.get(profile, 0.0)))
    if (
        inlet.shape != (*region.shape[1:], 3)
        or not np.allclose(inlet[..., 0], _inlet_area_average(axes, mean), rtol=0.0, atol=1e-13)
        or np.any(inlet[..., 1:] != 0.0)
    ):
        raise ValueError("入口须匹配原 PCB 双抛物线面积均值")
    return (
        axes,
        region,
        {
            "case": case["case_id"],
            "velocity_scale_m_s": mean,
            "density_kg_m3": density,
            "dynamic_viscosity_Pa_s": viscosity,
            "kinematic_viscosity_m2_s": viscosity / density,
            "linear_convection_fraction": linear,
            "max_steady_iterations": iterations,
        },
    )


def _file_sha256(path):
    """计算输入或求解产物的原始字节摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    """保存可独立核查的收据。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _half_spacing_axes(axes, *, uniform_parent):
    """沿原 h 网格重放 h/2 两分法，保留其算术和舍入顺序。"""
    chosen = []
    for edge in axes:
        parent = edge[::2]
        if uniform_parent:
            parent = np.linspace(parent[0], parent[-1], len(parent))
        half = parent[:-1, None] + np.diff(parent)[:, None] * np.array([0.0, 0.5])
        chosen.append(np.r_[half.ravel(), parent[-1]])
    return tuple(chosen)


def _same_axes(axes, candidate):
    """判断坐标差是否限于原两种网格生成顺序的舍入。"""
    return all(
        a.shape == b.shape and np.allclose(a, b, atol=1e-14, rtol=0.0)
        for a, b in zip(axes, candidate, strict=True)
    )


def prepare(case, folder):
    """仅在新的目标目录生成双精度原生网格与 OpenFOAM v1906 输入。"""
    axes, region, physics = _physics(case)
    folder = Path(folder).resolve()
    if folder.exists():
        raise FileExistsError(folder)
    native_axes = axes
    if case["profile"] in _CASES and region.shape == (80, 80, 48):
        inherited = _half_spacing_axes(axes, uniform_parent=physics["case"] == "pcb1")
        if _same_axes(axes, inherited):
            native_axes = inherited
    mesh = _polymesh(native_axes, region)
    driven, evidence = _geometry_audit(mesh, native_axes, physics["velocity_scale_m_s"])
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{folder.name}-", dir=folder.parent) as temp:
        staging = Path(temp) / "case"
        for part in ("0", "constant", "system"):
            (staging / part).mkdir(parents=True)
        _write_mesh(staging / "constant/polyMesh", mesh)
        _write_fields(staging / "0", driven, physics["velocity_scale_m_s"])
        _dictionaries(staging, physics)
        protocol = {
            "schema_version": 1,
            **physics,
            "family": "opencfd",
            "openfoam_version": "v1906",
            "application": "simpleFoam",
            "convection_scheme": "fixedBlended",
            "cartesian_shape": list(region.shape),
            "geometry_axes_and_region_sha256": _mesh_digest(native_axes, region),
            "case_grid_sha256": _mesh_digest(axes, region),
            "pressure_SI_conversion": "p_Pa = rho * p_kinematic",
            "zero_static_pressure_outlet": True,
            "zero_outward_velocity_normal_derivative": True,
            "body_force": "zero",
            "inlet_velocity": "exact face-area mean of dual parabola",
            "mesh_audit": evidence,
            "files_sha256": {name: _file_sha256(staging / name) for name in _DECK_FILES},
        }
        _write_json(staging / "case_protocol.json", protocol)
        if folder.exists():
            raise FileExistsError(folder)
        staging.rename(folder)
    return protocol


def _native_axes(axes, region, digest):
    """核对正式物理网格并重建归档中相差舍入量级的二倍细分坐标。"""
    if _mesh_digest(axes, region) == digest:
        return axes
    if region.shape == (80, 80, 48):
        for reline in (False, True):
            candidate = _half_spacing_axes(axes, uniform_parent=reline)
            if _same_axes(axes, candidate) and _mesh_digest(candidate, region) == digest:
                return candidate
    raise ValueError("OpenFOAM 网格摘要与当前 x/y/z 网格或材料编号不同")


def _terminal_directory(folder):
    """只取最新正迭代，拒绝遗漏字段的末步。"""
    times = [
        entry
        for entry in folder.iterdir()
        if entry.is_dir()
        and re.fullmatch(_NUMBER, entry.name)
        and np.isfinite(float(entry.name))
        and float(entry.name) > 0.0
    ]
    if not times:
        raise ValueError("未找到正迭代的 OpenFOAM 输出目录")
    final = max(times, key=lambda entry: float(entry.name))
    payload = {name: (final / name).read_bytes() for name in _FIELDS}
    path = folder / "log.simpleFoam"
    log = path.read_bytes()
    return (
        payload,
        final.name,
        log.decode("utf-8", errors="replace"),
        {
            "field_sha256": {name: _sha(data) for name, data in payload.items()},
            "solver_log_sha256": _sha(log),
            "solver_log": path.name,
        },
    )


def _mac_from_phi(axes, region, mesh, internal, boundary):
    """将 owner 外向的体积流量转成沿 +x、+y、+z 的面平均速度。"""
    widths = [np.diff(edge) for edge in axes]
    flux = np.concatenate((internal, *(boundary[name] for name in PATCHES))) * mesh.sign
    fields = {}
    for axis, key in enumerate(("ux", "uy", "uz")):
        shape = tuple(n + (i == axis) for i, n in enumerate(region.shape))
        area = np.expand_dims(np.multiply.outer(*(h for i, h in enumerate(widths) if i != axis)), axis)
        mac_flux = np.zeros(shape)
        selected = mesh.axis == axis
        mac_flux.flat[mesh.face_index[selected]] = flux[selected]
        fields[key] = mac_flux / area
    return fields


def read_solution(case, folder):
    """从已收敛的 OpenFOAM case 或封存字段中导入 U、Pa 压力和原生 phi。"""
    axes, region, physics = _physics(case)
    folder = Path(folder).resolve()
    protocol = json.loads((folder / "case_protocol.json").read_text(encoding="utf-8"))
    expected = {
        "schema_version": 1,
        **physics,
        "application": "simpleFoam",
        "family": "opencfd",
        "cartesian_shape": list(region.shape),
        "zero_static_pressure_outlet": True,
        "zero_outward_velocity_normal_derivative": True,
        "body_force": "zero",
    }
    for name, value in expected.items():
        recorded = protocol.get(name)
        if (
            name == "case" and value in _LEGACY_PROFILES
            and recorded == _LEGACY_PROFILES[value] and case["profile"] == value
            and digest(case) == _YAML_BASELINES[value][0]
        ):
            continue
        if recorded != value:
            raise ValueError(f"OpenFOAM 协议的 {name} 与 PCB 物理工况不符")
    if protocol.get("convection_scheme", "fixedBlended") != "fixedBlended":
        raise ValueError("OpenFOAM 对流格式与原方案 fixedBlended 不符")
    archived = (folder / "fields").is_dir()
    if "case_grid_sha256" in protocol and protocol["case_grid_sha256"] != _mesh_digest(axes, region):
        raise ValueError("坐标或材料编号与生成时物理网格不同")
    native_axes = _native_axes(axes, region, protocol.get("geometry_axes_and_region_sha256"))
    if archived:
        payload, step, log, origin = _archive(folder)
    else:
        hashes = protocol.get("files_sha256", {})
        for name in _DECK_FILES:
            if hashes.get(name) != _file_sha256(folder / name):
                raise ValueError(f"OpenFOAM 原始输入 {name} 的字节摘要不符")
        payload, step, log, origin = _terminal_directory(folder)
    solver = _solver_evidence(log, step, physics["max_steady_iterations"])
    if not solver["passes"]:
        raise ValueError("缺少匹配末步、SIMPLE 收敛及正常退出的 v1906 日志")
    check_log = folder / "log.checkMesh"
    if check_log.is_file() and re.search(rb"(?m)^Mesh OK\.[ \t\r]*$", check_log.read_bytes()) is None:
        raise ValueError("checkMesh 未确认 Mesh OK")
    mesh = _polymesh(native_axes, region)
    inlet_count = int(np.prod(region.shape[1:]))
    count = len(mesh.cell_volume)
    recorded_mesh = protocol.get("mesh_audit", {})
    if (
        recorded_mesh.get("fluid_cells") != count
        or recorded_mesh.get("internal_faces") != len(mesh.neighbour)
        or recorded_mesh.get("boundary_faces") != mesh.patches
        or mesh.patches["inlet"] != inlet_count
    ):
        raise ValueError("OpenFOAM 的格心与面片数量不匹配")
    velocity, _ = _field(payload["U"], "U", count, time=step)
    p_kinematic, _ = _field(payload["p"], "p", count, time=step)
    phi, boundary = _field(payload["phi"], "phi", len(mesh.neighbour), mesh.patches, time=step)
    nominal = float(physics["velocity_scale_m_s"] * np.ptp(axes[1]) * np.ptp(axes[2]))
    native = _native_flux(phi, boundary, mesh, nominal)
    if not native["passes"]:
        raise ValueError(f"原生 OpenFOAM 面流量未通过守恒与进出流检查 {native}")
    expected_inlet = _inlet_area_average(axes, physics["velocity_scale_m_s"])
    fields = _mac_from_phi(native_axes, region, mesh, phi, boundary)
    inlet_error = float(np.max(np.abs(fields["ux"][0] - expected_inlet)))
    if inlet_error > 1e-6 * float(np.max(expected_inlet)):
        raise ValueError("原生入口 phi 的逐面顺序或给定速度不符")
    fields.update(velocity=velocity, pressure=physics["density_kg_m3"] * p_kinematic)
    log_continuity = solver["final_log_continuity"]
    solver["phi_matches_log_final_continuity"] = bool(
        np.isclose(
            log_continuity["sum_local"], native["divergence_volume_weighted_abs_s-1"], rtol=1e-4, atol=1e-12
        )
        and np.isclose(
            log_continuity["global"], native["divergence_volume_weighted_signed_s-1"], rtol=1e-4, atol=1e-12
        )
    )
    if not solver["phi_matches_log_final_continuity"]:
        raise ValueError("OpenFOAM 原生 phi 与求解日志的连续性值不符")
    diagnostics = {
        **origin,
        "source": "sealed_openfoam_archive" if archived else "openfoam_time_directory",
        "openfoam_version": "v1906",
        "simple_iterations": float(step),
        "convection_scheme": "fixedBlended",
        "linear_convection_fraction": physics["linear_convection_fraction"],
        "protocol_sha256": _file_sha256(folder / "case_protocol.json"),
        "grid_sha256": _mesh_digest(axes, region),
        "native_grid_sha256": _mesh_digest(native_axes, region),
        "grid_roundoff_max_m": max(
            float(np.max(np.abs(left - right))) for left, right in zip(axes, native_axes, strict=True)
        ),
        "pressure_units": "Pa",
        "pressure_gauge": "zero static pressure at outlet",
        "fields_cell_order": "C order of region == 0",
        "checkMesh_passed": check_log.is_file(),
        "native_face_flux": native,
        "solver": solver,
        "inlet_face_error_max_m_s": inlet_error,
    }
    return fields, diagnostics


def _find_solver(executable):
    """优先使用当前 Python 所在 Conda 前缀的原生 Windows 包。"""
    if os.name == "nt" and str(executable) == "simpleFoam":
        local = Path(sys.prefix) / "Library" / "OpenFOAM-v1906" / "bin" / "simpleFoam.exe"
        if local.is_file():
            return str(local)
    binary = shutil.which(str(executable))
    return str(Path(binary).resolve()) if binary else None


def _run_openfoam(binary, folder):
    env = os.environ.copy()
    if os.name == "nt":
        bindir = Path(binary).resolve().parent
        root = bindir.parent
        if (root / "etc" / "controlDict").is_file():
            env.update(
                WM_PROJECT_DIR=root.as_posix(),
                WM_PROJECT="OpenFOAM",
                WM_PROJECT_VERSION="v1906",
                FOAM_ETC=(root / "etc").as_posix(),
                FOAM_APPBIN=bindir.as_posix(),
                FOAM_LIBBIN=bindir.as_posix(),
                PATH=str(bindir) + os.pathsep + env["PATH"],
            )

    def launch(program, log):
        with log.open("xb") as stream:
            code = subprocess.run(
                [str(program), "-case", folder.as_posix()],
                cwd=folder.parent,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ).returncode
        if code:
            tail = log.read_bytes()[-1200:].decode("utf-8", errors="replace")
            raise RuntimeError(f"{Path(program).name} 退出码 {code}，请检查 {log.name}\n{tail}")

    checker = shutil.which("checkMesh", path=str(Path(binary).parent))
    if checker:
        log = folder / "log.checkMesh"
        launch(checker, log)
        if re.search(rb"(?m)^Mesh OK\.[ \t\r]*$", log.read_bytes()) is None:
            raise ValueError("checkMesh 未确认 Mesh OK")
    launch(binary, folder / "log.simpleFoam")


def solve_openfoam(case, folder, executable="simpleFoam"):
    """在当前机器执行真实 OpenFOAM v1906，绝不在失败后切换为回放。"""
    binary = _find_solver(executable)
    if not binary:
        raise FileNotFoundError(f"找不到 OpenFOAM v1906 simpleFoam 可执行文件：{executable}")
    start = monotonic()
    folder = Path(folder).resolve()
    if folder.exists():
        raise FileExistsError(folder)
    if not re.fullmatch(r"[a-zA-Z0-9._:/-]+", folder.as_posix()):
        # 旧版 OpenFOAM 的 fileName 对空格、中文等字符支持有限。
        with TemporaryDirectory(prefix="pcbfoam_") as tmp:
            work = Path(tmp).resolve() / "openfoam"
            if not re.fullmatch(r"[a-zA-Z0-9._:/-]+", work.as_posix()):
                raise ValueError("OpenFOAM v1906 临时路径含不支持的字符，请设置纯英文无空格的 TMPDIR 或 --output")
            prepare(case, work)
            try:
                _run_openfoam(binary, work)
            finally:
                shutil.copytree(work, folder)
    else:
        prepare(case, folder)
        _run_openfoam(binary, folder)
    fields, diagnostics = read_solution(case, folder)
    diagnostics.update(program=Path(binary).name, elapsed_seconds=monotonic() - start)
    _write_json(folder / "solve_receipt.json", diagnostics)
    return fields, diagnostics


# ── 3. 可选的均匀网格 MAC 求解器，沿用 PCB2 的交错投影方案 ─────


MOMENTUM_TOLERANCE = 2.0e-5
DIVERGENCE_TOLERANCE = 2.0e-5
FLUX_TOLERANCE = 1.0e-6


class BoxPressureCG:
    """Precondition the masked MAC Poisson equation by its full-box mixed-BC inverse."""

    def __init__(self, grid, workers):
        self.shape = tuple(grid.cells)
        self.fluid_ids = grid.fluid_ids
        self.matrix = grid.poisson
        self.workers = workers
        modes = [np.arange(n) + (0.5 if i == 0 else 0) for i, n in enumerate(self.shape)]
        eigen = [
            4 * np.sin(np.pi * k / (2 * n)) ** 2 / h**2 for k, n, h in zip(modes, self.shape, grid.spacing)
        ]
        self.eigenvalues = eigen[0][:, None, None] + eigen[1][None, :, None] + eigen[2][None, None, :]
        self.previous = np.zeros(len(self.fluid_ids))
        self.calls = 0
        self.iterations = 0
        self.max_iterations = 0

    def _whole_box(self, residual):
        data = np.zeros(self.shape)
        data.flat[self.fluid_ids] = residual
        modes = dct(data, axis=0, type=4, norm="ortho", workers=self.workers, overwrite_x=True)
        modes = dctn(modes, axes=(1, 2), type=2, norm="ortho", workers=self.workers, overwrite_x=True)
        modes /= self.eigenvalues
        data = idctn(modes, axes=(1, 2), type=2, norm="ortho", workers=self.workers, overwrite_x=True)
        data = idct(data, axis=0, type=4, norm="ortho", workers=self.workers, overwrite_x=True)
        return data.ravel()[self.fluid_ids]

    @staticmethod
    def _dot(a, b):
        # A local inner product avoids multithreaded BLAS startup for each CG vector.
        return np.einsum("i,i->", a, b)

    def __call__(self, rhs):
        """Project with the original relative and absolute CG tolerances."""
        solution = self.previous.copy()
        residual = rhs - self.matrix @ solution
        threshold = max((5.0e-9) ** 2 * self._dot(rhs, rhs), (2.0e-10) ** 2)
        energy = 0.0
        direction = np.zeros_like(rhs)
        for count in range(181):
            if self._dot(residual, residual) <= threshold:
                self.previous = solution
                self.calls += 1
                self.iterations += count
                self.max_iterations = max(self.max_iterations, count)
                return solution
            if count == 180:
                break
            preconditioned = self._whole_box(residual)
            next_energy = self._dot(residual, preconditioned)
            direction *= next_energy / energy if count else 0.0
            direction += preconditioned
            image = self.matrix @ direction
            alpha = next_energy / self._dot(direction, image)
            solution += alpha * direction
            residual -= alpha * image
            energy = next_energy
        raise RuntimeError("MAC pressure projection did not reach its CG tolerance in 180 iterations")


def _grid_coords(axes):
    """按 C 顺序生成张量积节点坐标。"""
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


class OpenPCBMAC:
    """有限体积内面速度和开口法向速度均作为压力投影自由度。"""

    def __init__(self, axes, region, inlet, central_fraction, viscosity, workers):
        """建立壁面速度、真实出口压力条件及离散粘性通量。"""
        self.cells, self.edges = np.asarray(region.shape), axes
        self.spacing = np.asarray([(edge[-1] - edge[0]) / n for edge, n in zip(axes, self.cells)])
        self.centers = [(edge[1:] + edge[:-1]) / 2.0 for edge in axes]
        self.coords = _grid_coords(self.centers)
        self.fluid = region == 0
        self.viscosity, self.central_fraction = viscosity, central_fraction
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
                values.reshape(shape)[0] = inlet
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
        self.poisson = (self.gradient.T @ self.gradient.multiply(self.volume_factor[:, None])).tocsr()
        self.pressure_solve = BoxPressureCG(self, workers)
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

    def project(self, velocity, dt):
        """解开口零压力增量的 Poisson 方程并守恒校正全部自由面。"""
        rhs = -self.divergence(velocity) / dt
        correction = self.pressure_solve(rhs)
        residual = self.poisson @ correction - rhs
        return velocity - dt * (self.gradient @ correction), correction, float(np.max(np.abs(residual)))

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


def _nested_levels(edges, fluid, inlet):
    """Coarsen only where every parent cell is entirely solid or entirely fluid."""
    for factor in (4, 2, 1):
        if any(n % factor or n // factor < 3 for n in fluid.shape):
            continue
        coarse = fluid[::factor, ::factor, ::factor]
        if factor != 1 and not np.array_equal(
            coarse.repeat(factor, 0).repeat(factor, 1).repeat(factor, 2), fluid
        ):
            continue
        ax = tuple(edge[::factor] for edge in edges)
        ny, nz = coarse.shape[1:]
        coarse_inlet = inlet.reshape(ny, factor, nz, factor).mean(axis=(1, 3))
        yield ax, coarse, coarse_inlet


def _initial_velocity(grid, previous):
    if previous is None:
        return np.zeros(grid.nvelocity)
    axes, faces = previous
    centers = [(x[1:] + x[:-1]) * 0.5 for x in axes]
    initial = np.zeros(grid.nvelocity)
    for axis, field in enumerate(faces):
        support = [axes[d] if d == axis else centers[d] for d in range(3)]
        interpolate = RegularGridInterpolator(support, field, bounds_error=False, fill_value=None)
        initial[grid.component_slices[axis]] = interpolate(grid.face_coords[axis][grid.active[axis]])
    return initial


def _flow_diagnostics(grid, velocity, pressure, closure):
    faces = [field.reshape(shape) for field, shape in zip(grid.full_faces(velocity), grid.shapes)]
    flow = faces[0].sum(axis=(1, 2)) * np.prod(grid.spacing[1:])
    div = grid.divergence(velocity)
    momentum = grid.momentum_rhs(velocity, pressure)
    momentum_max = float(np.max(np.abs(momentum)))
    divergence_max = float(np.max(np.abs(div)))
    flux_error = float(np.max(np.abs(flow / flow[0] - 1)))
    converged = (
        momentum_max < MOMENTUM_TOLERANCE
        and divergence_max < DIVERGENCE_TOLERANCE
        and flux_error < FLUX_TOLERANCE
    )
    return {
        "converged": converged,
        "max_momentum_residual_m_s2": momentum_max,
        "rms_momentum_residual_m_s2": float(np.sqrt(np.mean(momentum**2))),
        "max_divergence_s_inv": divergence_max,
        "rms_divergence_s_inv": float(np.sqrt(np.mean(div**2))),
        "inlet_flow_m3_s": float(flow[0]),
        "outlet_flow_m3_s": float(flow[-1]),
        "section_flux_max_relative_deviation": flux_error,
        "outlet_backflow_faces": int(np.count_nonzero(faces[0][-1] < 0)),
        "poisson_residual_max": closure,
        "projection_calls": grid.pressure_solve.calls,
        "cg_iterations": grid.pressure_solve.iterations,
        "maximum_cg_iterations_per_projection": grid.pressure_solve.max_iterations,
    }


def _advance(grid, initial, max_steps, on_progress):
    """The native three-stage projected SSPRK scheme, starting from a divergence-free field."""
    start = time.monotonic()
    velocity, _, _ = grid.project(initial, 1.0)
    viscous_rate = 2 * grid.viscosity * np.sum(grid.spacing**-2)
    zero_pressure = np.zeros(grid.npressure)
    dt = 0.0

    def forward(current):
        return grid.project(current + dt * grid.momentum_rhs(current, zero_pressure), dt)

    for step in range(1, max_steps + 1):
        faces = grid.full_faces(velocity)
        advective_rate = sum(np.max(np.abs(field)) / h for field, h in zip(faces, grid.spacing))
        dt = 0.8 / float(advective_rate + viscous_rate)
        first, _, _ = forward(velocity)
        second, _, _ = forward(first)
        third, _, _ = forward(0.75 * velocity + 0.25 * second)
        velocity = (velocity + 2 * third) / 3

        if step == 1 or step % 100 == 0 or step == max_steps:
            _, pressure, closure = forward(velocity)
            stats = _flow_diagnostics(grid, velocity, pressure, closure)
            if not np.isfinite(velocity).all() or not np.isfinite(stats["max_momentum_residual_m_s2"]):
                raise RuntimeError("MAC time stepping produced non-finite fields")
            stats.update(steps=step, seconds=time.monotonic() - start, pseudo_timestep_s=dt)
            on_progress(stats)
            if stats["converged"]:
                return velocity, pressure, stats
    raise RuntimeError(f"Native MAC residual thresholds were not satisfied within {max_steps} steps")


def _atomic_progress(path, contents):
    """Write a complete interim diagnostic record for long-running local solves."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(contents, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def solve_mac(case, folder, *, max_steps=12000, workers=2):
    """Return full face speeds, C-order fluid-center fields and convergence diagnostics."""
    if max_steps < 1 or workers < 1:
        raise ValueError("MAC requires at least one time step and one DCT worker")
    edges = axes(case)
    fluid = case["fluid_mask"]
    if min(fluid.shape) < 3 or any(
        not np.allclose(np.diff(edge), (edge[-1] - edge[0]) / n, atol=1e-14, rtol=0.0)
        for edge, n in zip(edges, fluid.shape)
    ):
        raise ValueError("MAC 需要每轴至少 3 格且均匀，几何引入额外分割时请对齐网格或使用 OpenFOAM")
    inlet = case["inlet_velocity"]
    if (
        not fluid[0].all()
        or not fluid[-1].all()
        or np.any(inlet[..., 1:])
        or np.any(case["body_force"])
        or "cut_velocity" in case
        or case["outlet_pressure"] != 0.0
    ):
        raise ValueError(
            "MAC flow requires full x faces, axial inlet, zero body force and static outlet pressure zero"
        )

    path = Path(folder) / "mac_flow_progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics = {
        "method": "staggered finite-volume momentum, pressure projection and SSPRK3",
        "initialization": "zero velocity on the coarsest level, local solved-field prolongation thereafter",
        "pressure_solver": "DCT-preconditioned conjugate gradients",
        "pressure_outlet": "zero static face pressure and zero outward viscous derivative",
        "central_advection_fraction": float(case.get("meta", {}).get("linear_convection_fraction", 0.95)),
        "source_case": case["case_id"],
        "momentum_tolerance_m_s2": MOMENTUM_TOLERANCE,
        "divergence_tolerance_s_inv": DIVERGENCE_TOLERANCE,
        "flux_relative_tolerance": FLUX_TOLERANCE,
        "levels": [],
    }
    previous = None
    for ax, grid_fluid, grid_inlet in _nested_levels(edges, fluid, inlet[..., 0]):
        grid = OpenPCBMAC(
            ax,
            ~grid_fluid,
            grid_inlet,
            diagnostics["central_advection_fraction"],
            case["dynamic_viscosity"] / case["density"],
            workers,
        )
        level = {
            "shape": list(grid_fluid.shape),
            "spacing_m": grid.spacing.tolist(),
            "fluid_cells": grid.npressure,
            "free_faces": grid.nvelocity,
        }
        diagnostics["levels"].append(level)
        _atomic_progress(path, diagnostics)

        def progress(stats):
            level.update(stats)
            _atomic_progress(path, diagnostics)

        velocity, kinetic_pressure, _ = _advance(grid, _initial_velocity(grid, previous), max_steps, progress)
        faces = [field.reshape(shape) for field, shape in zip(grid.full_faces(velocity), grid.shapes)]
        previous = ax, faces
        if grid_fluid.shape == fluid.shape:
            pressure = case["density"] * kinetic_pressure
            fields = dict(zip(("ux", "uy", "uz"), faces))
            fields.update(velocity=grid.cell_velocity(velocity), pressure=pressure)
            p_min = kinetic_pressure[grid.pressure_map[0]] * case["density"]
            p_next = kinetic_pressure[grid.pressure_map[1]] * case["density"]
            diagnostics.update(
                converged=True,
                levels_complete=len(diagnostics["levels"]),
                pressure_drop_Pa=float(np.mean(1.5 * p_min - 0.5 * p_next)),
            )
            _atomic_progress(path, diagnostics)
            return fields, diagnostics
    raise RuntimeError("MAC solver did not reach the requested grid")


# ── 4. 冻结法向面速度，求解一阶迎风能量方程 ───────────────────


def _check_mac(region, velocity, widths, volume):
    """检查给定面场的形状、流体质量守恒以及闭面法向速度。"""
    fluid = region == 0
    if not fluid[[0, -1]].all():
        raise ValueError("PCB 参考算子要求 x 两端为全流体开口")
    divergence = np.zeros(region.shape, dtype=np.float64)
    wall_normal_max = 0.0
    for axis, values in enumerate(velocity):
        shape = tuple(n + (i == axis) for i, n in enumerate(region.shape))
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"u{'xyz'[axis]} 需要形状 {shape} 的有限面速度")
        normal = np.moveaxis(values, axis, 0)
        open_cells = np.moveaxis(fluid, axis, 0)
        closed_face = ~(open_cells[:-1] & open_cells[1:])
        wall_normal_max = max(wall_normal_max, float(np.max(np.abs(normal[1:-1][closed_face]), initial=0.0)))
        if axis:
            wall_normal_max = max(wall_normal_max, float(np.max(np.abs(normal[[0, -1]]))))
        divergence += np.moveaxis(np.diff(normal, axis=0) / widths[axis][:, None, None], 0, axis)

    area = np.outer(widths[1], widths[2])
    u_in, u_out = velocity[0][0], velocity[0][-1]
    inlet, outlet = float(np.sum(u_in * area)), float(np.sum(u_out * area))
    max_divergence = float(np.max(np.abs(divergence[fluid])))
    if (
        max_divergence > 2e-5
        or wall_normal_max > 1e-9
        or min(inlet, outlet) <= 0.0
        or abs(outlet - inlet) > 1e-6 * inlet
        or np.min(u_in) < -1e-9
    ):
        raise ValueError(
            f"MAC 不满足 PCB 温度参考的质量守恒或壁面条件：散度 {max_divergence:g} s⁻¹，"
            f"闭面法向速度 {wall_normal_max:g} m/s，输入 {inlet:g}，输出 {outlet:g} m³/s"
        )
    return {
        "inlet_m3_s": inlet,
        "outlet_m3_s": outlet,
        "net_outward_m3_s": outlet - inlet,
        "divergence_max_s_inv": max_divergence,
        "divergence_rms_s_inv": float(np.sqrt(np.average(divergence[fluid] ** 2, weights=volume[fluid]))),
        "wall_normal_speed_max_m_s": wall_normal_max,
        "negative_outlet_faces": int(np.count_nonzero(u_out < 0.0)),
        "negative_outlet_flux_m3_s": float(np.sum(np.maximum(-u_out, 0.0) * area)),
    }


def _assemble(case, velocity, widths):
    """把各面的导热和迎风焓以同值异号装配到相邻两个单元。"""
    region = case["region"]
    ids = np.arange(region.size).reshape(region.shape)
    conductivity = np.asarray(case["conductivity"], dtype=np.float64)[region]
    capacity = float(case["density"] * case["specific_heat"])
    rows, cols, values, faces = [], [], [], []
    for axis, u in enumerate(velocity):
        c, k = np.moveaxis(ids, axis, 0), np.moveaxis(conductivity, axis, 0)
        span = widths[axis][:, None, None]
        area = np.multiply.outer(*(w for i, w in enumerate(widths) if i != axis))
        g = area / (0.5 * span[:-1] / k[:-1] + 0.5 * span[1:] / k[1:])
        advective = capacity * np.moveaxis(u, axis, 0)[1:-1] * area
        a = (g + np.maximum(advective, 0.0)).ravel()
        b = (-g + np.minimum(advective, 0.0)).ravel()
        lo, hi = c[:-1].ravel(), c[1:].ravel()
        rows.extend((lo, lo, hi, hi))
        cols.extend((lo, hi, lo, hi))
        values.extend((a, b, -a, -b))
        faces.append((lo, hi, g.ravel(), advective.ravel()))

    area = np.outer(widths[1], widths[2])
    inlet = 2 * conductivity[0] * area / widths[0][0]
    outlet = capacity * velocity[0][-1] * area
    ends = np.concatenate((ids[0].ravel(), ids[-1].ravel()))
    rows.append(ends)
    cols.append(ends)
    values.append(np.concatenate((inlet.ravel(), outlet.ravel())))
    matrix = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(region.size, region.size),
        dtype=np.float64,
    ).tocsc()
    return matrix, faces, inlet, outlet


def _solve(matrix, rhs, region):
    if not rhs.any():
        return np.zeros_like(rhs), {"method": "zero_rhs_exact", "iterations": 0, "exit_flag": 0}
    if matrix.shape[0] <= 4096:
        return spsolve(matrix, rhs), {"method": "sparse_direct_SuperLU", "iterations": 0, "exit_flag": 0}

    # PCB 原参考用流体对角、固体稀疏 LU 分块预条件，避免全场直接分解。
    matrix = matrix.tocsr()
    solid = np.flatnonzero(region.ravel() != 0)
    factor = splu(matrix[solid, :][:, solid].tocsc()) if solid.size else None
    inverse_diagonal = 1.0 / matrix.diagonal()
    iterations = 0

    def apply_preconditioner(r):
        result = inverse_diagonal * r
        if factor is not None:
            result[solid] = factor.solve(r[solid])
        return result

    def count_iteration(_):
        nonlocal iterations
        iterations += 1

    preconditioner = LinearOperator(matrix.shape, matvec=apply_preconditioner, dtype=np.float64)
    rise, flag = bicgstab(
        matrix, rhs, M=preconditioner, rtol=2e-11, atol=0.0, maxiter=10000, callback=count_iteration
    )
    if flag != 0:
        raise RuntimeError(f"BiCGSTAB 未收敛：退出码 {flag}，迭代 {iterations} 次")
    return rise, {
        "method": "BiCGSTAB_fluid_Jacobi_solid_block_LU",
        "iterations": iterations,
        "exit_flag": flag,
        "relative_tolerance": 2e-11,
        "solid_block_size": int(solid.size),
        "solid_factor_nnz": int(factor.L.nnz + factor.U.nnz) if factor is not None else 0,
    }


def solve_heat(case, fields):
    """从 ux/uy/uz（m/s）返回同网格绝对温度（K）和可序列化诊断。"""
    started = perf_counter()
    region = case["region"]
    edges = axes(case)
    widths = tuple(np.asarray(np.diff(edge), dtype=np.float64) for edge in edges)
    volume = np.einsum("i,j,k->ijk", *widths)
    components = tuple(np.asarray(fields[key]) for key in ("ux", "uy", "uz"))
    if any(u.dtype.kind not in "fiu" for u in components):
        raise ValueError("MAC 面速度须为实数")
    velocity = tuple(np.asarray(u, dtype=np.float64) for u in components)
    mass = _check_mac(region, velocity, widths, volume)
    matrix, faces, inlet_coef, outlet_coef = _assemble(case, velocity, widths)
    rhs = np.asarray(case["source"], dtype=np.float64)[region.ravel()] * volume.ravel()
    rise, solver = _solve(matrix, rhs, region)
    residual = matrix @ rise - rhs
    rhs_l2 = float(np.linalg.norm(rhs))
    residual_l2 = float(np.linalg.norm(residual))
    if not np.isfinite(rise).all() or residual_l2 > max(1e-10, 1e-8 * rhs_l2):
        raise RuntimeError(f"有限体积温度线性残差未达标：L2 {residual_l2:g} W")

    # 直接以内部温差和迎风显焓重算通量，独立检查矩阵残差与逐区功率收支。
    net_outward = np.zeros_like(rise)
    for lo, hi, conductance, advection in faces:
        flux = conductance * (rise[lo] - rise[hi]) + advection * np.where(
            advection >= 0.0, rise[lo], rise[hi]
        )
        net_outward[lo] += flux
        net_outward[hi] -= flux
    shape = region.shape
    rise = rise.reshape(shape)
    inlet_power, outlet_power = inlet_coef * rise[0], outlet_coef * rise[-1]
    outward_3d = net_outward.reshape(shape)
    outward_3d[0] += inlet_power
    outward_3d[-1] += outlet_power
    inlet, outlet = float(inlet_power.sum()), float(outlet_power.sum())
    source_power = float(rhs.sum())
    energy_defect = inlet + outlet - source_power
    absolute_source = float(np.abs(rhs).sum())
    if abs(energy_defect) > max(1e-10, 1e-8 * absolute_source):
        raise RuntimeError(f"有限体积温度未达到整域热平衡：净缺陷 {energy_defect:g} W")

    temperature = rise + float(case["inlet_temperature"])
    peak = np.unravel_index(int(np.argmax(temperature)), shape)
    stats, energy_regions = {}, {}
    for i, name in enumerate(case["region_names"]):
        mask = region == i
        selected = temperature[mask]
        stats[name] = {
            "cells": int(selected.size),
            "min_K": float(selected.min()),
            "max_K": float(selected.max()),
            "volume_mean_K": float(np.average(selected, weights=volume[mask])),
        }
        q_source, q_outward = float(rhs[mask.ravel()].sum()), float(outward_3d[mask].sum())
        energy_regions[name] = {
            "source_W": q_source,
            "net_outward_W": q_outward,
            "defect_W": q_outward - q_source,
        }
    return temperature, {
        "method": "first_order_upwind_FVM",
        "precision": "float64",
        "grid": list(shape),
        "matrix_nnz": int(matrix.nnz),
        "elapsed_seconds": perf_counter() - started,
        "solver": solver,
        "mass": mass,
        "linear_residual": {
            "l2_W": residual_l2,
            "max_W": float(np.abs(residual).max()),
            "relative_l2": residual_l2 / rhs_l2 if rhs_l2 else None,
            "face_residual_max_W": float(np.abs(net_outward - rhs).max()),
            "matrix_face_discrepancy_max_W": float(np.abs(net_outward - rhs - residual).max()),
        },
        "heat_balance": {
            "enthalpy_zero_temperature_K": case["inlet_temperature"],
            "source_total_W": source_power,
            "inlet_conductive_outward_W": inlet,
            "outlet_advective_outward_W": outlet,
            "external_outward_W": inlet + outlet,
            "defect_W": energy_defect,
            "relative_defect": abs(energy_defect) / absolute_source if absolute_source else None,
            "outlet_advection": "signed face flow times interior sensible enthalpy",
            "regions": energy_regions,
        },
        "temperature": {
            "min_K": float(temperature.min()),
            "max_K": float(temperature[peak]),
            "peak_center_m": [float((edge[i] + edge[i + 1]) / 2) for edge, i in zip(edges, peak)],
            "peak_region": case["region_names"][region[peak]],
            "regions": stats,
        },
    }


# ── 5. 标准物理场、界面和参考场的 H5 写出 ────────────────────


def save_case(path, c):
    """以 SI 量写物理输入。"""
    validate(c, c["inlet_temperature"] is not None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as f:
        f.attrs["schema_version"] = "pcb-cht-1"
        f["metadata_json"] = json.dumps(c["meta"], ensure_ascii=False, allow_nan=False)

        def put(name, data, unit):
            ds = f.create_dataset(
                name,
                data=data,
                **({"compression": "gzip", "compression_opts": 1} if np.size(data) > 128 else {}),
            )
            ds.attrs["unit"] = unit

        for key in EDGES:
            put("grid/" + key, c[key], "m")
        put("grid/region", c["region"], "1")
        put("materials/conductivity", c["conductivity"], "W/(m K)")
        put("materials/source", c["source"], "W/m^3")
        put("flow/inlet_velocity", c["inlet_velocity"], "m/s")
        put("flow/outlet_pressure", c["outlet_pressure"], "Pa")
        put("flow/body_force", c["body_force"], "N/m^3")


def array_sha256(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def _boundaries(c):
    # x-/x+/y-/y+/z-/z+、流固、固固。其余的同材料内面由相邻格隐式确定。
    r = c["region"]
    ids = np.arange(r.size).reshape(r.shape)
    edges = axes(c)
    centers = [(e[1:] + e[:-1]) / 2 for e in edges]
    blocks = []
    for axis in range(3):
        pad = [(int(i == axis), int(i == axis)) for i in range(3)]
        extended = np.pad(ids, pad, constant_values=-1)
        lo = np.take(extended, np.arange(r.shape[axis] + 1), axis)
        hi = np.take(extended, np.arange(1, r.shape[axis] + 2), axis)
        idx = np.nonzero((lo < 0) | (hi < 0) | (r.ravel()[lo] != r.ravel()[hi]))
        low, high = lo[idx], hi[idx]
        owner = np.where(low < 0, high, low)
        neighbor = np.where(low < 0, -1, high)
        mixed = (r.ravel()[low] == 0) | (r.ravel()[high] == 0)
        kind = np.where(low < 0, 2 * axis, np.where(high < 0, 2 * axis + 1, np.where(mixed, 6, 7)))
        normal = np.zeros((len(low), 3), dtype=np.int8)
        normal[:, axis] = np.where(low < 0, -1, 1)
        xyz = np.column_stack([(edges[i] if i == axis else centers[i])[idx[i]] for i in range(3)])
        area = np.prod([np.diff(edges[i])[idx[i]] for i in range(3) if i != axis], axis=0)
        blocks.append(
            dict(
                kind=kind.astype("u1"),
                owner=owner,
                neighbor=neighbor,
                normal=normal,
                center_m=xyz,
                area_m2=area,
                face_ijk=np.column_stack(idx),
            )
        )
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def _conditions(c):
    wall = dict(velocity_m_s=[0, 0, 0], dp_dn_Pa_m=0, outward_conductive_flux_W_m2=0)
    return [
        dict(
            name="x_min",
            velocity_dataset="/flow/inlet_velocity",
            dp_dn_Pa_m=0,
            temperature_K=c["inlet_temperature"],
        ),
        dict(
            name="x_max",
            du_dn_s_inv=[0, 0, 0],
            pressure_Pa=c["outlet_pressure"],
            outward_conductive_flux_W_m2=0,
        ),
        *(dict(name=side, **wall) for side in ("y_min", "y_max", "z_min", "z_max")),
        dict(
            name="fluid_solid",
            velocity_m_s=[0, 0, 0],
            dp_dn_Pa_m=0,
            thermal="ideal_contact",
            contact_resistance_m2K_W=0,
        ),
        dict(name="solid_solid", thermal="ideal_contact", contact_resistance_m2K_W=0),
    ]


def export_h5(path, c, fields, temperature, provenance):
    path = Path(path)
    mask = c["fluid_mask"]
    shape = mask.shape
    n = int(mask.sum())
    coords = np.column_stack(
        [((e[:-1] + e[1:]) / 2)[idx] for e, idx in zip(axes(c), np.where(mask), strict=True)]
    )
    save_case(path, c)
    with h5py.File(path, "a") as f:
        ref = f.create_group("reference")
        ref.attrs.update(
            format="pcb-fvm-1", physical_sha256=c["fingerprint"], order="C xyz; centers on region==0"
        )
        ref["provenance_json"] = json.dumps(provenance, ensure_ascii=False, allow_nan=False)

        def put(name, data, unit, expected):
            data = np.asarray(data)
            if data.shape != expected or not np.isfinite(data).all():
                raise ValueError(f"{name} 维度或数值不正确，应为 {expected}")
            ds = f.create_dataset(
                name, data=data, compression="gzip", compression_opts=1, shuffle=True, fletcher32=True
            )
            ds.attrs.update(unit=unit, sha256=array_sha256(data))

        for axis, key in enumerate(("ux", "uy", "uz")):
            put(
                "reference/flow/" + key,
                fields[key],
                "m/s",
                tuple(s + (i == axis) for i, s in enumerate(shape)),
            )
        put("reference/flow/coords_m", coords, "m", (n, 3))
        put("reference/flow/volume_m3", volumes(c)[mask], "m^3", (n,))
        put("reference/flow/velocity_m_s", fields["velocity"], "m/s", (n, 3))
        put("reference/flow/pressure_Pa", fields["pressure"], "Pa", (n,))
        put("reference/temperature", temperature, "K", shape)
        f["boundary/conditions_json"] = json.dumps(_conditions(c), ensure_ascii=False, allow_nan=False)
        for key, arr in _boundaries(c).items():
            put("boundary/" + key, arr, {"center_m": "m", "area_m2": "m^2"}.get(key, "1"), arr.shape)
    # 在不导入神经求解器的条件下检查写出的每个数值场。
    with h5py.File(path, "r") as f:

        def verify(key, item):
            if isinstance(item, h5py.Dataset) and "sha256" in item.attrs:
                if item.attrs["sha256"] != array_sha256(item[()]):
                    raise IOError(f"H5 字段 {key} 的回读校验失败")

        f.visititems(verify)


# ── 6. 逐格、逐面的流动和温度 CSV ────────────────────────────


_BATCH = 32768
_FLOAT = "%.17g"
_AXES = "xyz"


def _batches(size):
    for begin in range(0, size, _BATCH):
        yield np.arange(begin, min(begin + _BATCH, size), dtype=np.int64)


def _write(path, columns, *, append=False):
    import pandas as pd

    pd.DataFrame(columns).to_csv(
        path,
        mode="a" if append else "w",
        header=not append,
        index=False,
        float_format=_FLOAT,
        encoding="utf-8",
        lineterminator="\n",
    )


def _csv_field(values, shape, name):
    values = np.asarray(values)
    if values.shape != shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"{name} 需要形状 {shape} 的有限实数")
    return values.astype(np.float64, copy=False)


def _write_shared(folder, case, edges):
    shape = case["region"].shape
    rows = len(case["region_names"])
    occupied_fluid = np.arange(rows) == 0
    _write(
        folder / "grid_edges.csv",
        {
            "axis": np.repeat(list(_AXES), [len(edge) for edge in edges]),
            "edge_index": np.concatenate([np.arange(len(edge)) for edge in edges]),
            "coordinate_m": np.concatenate(edges),
        },
    )
    _write(
        folder / "materials.csv",
        {
            "region_id": np.arange(rows),
            "region_name": case["region_names"],
            "phase": np.where(occupied_fluid, "fluid", "solid"),
            "thermal_conductivity_W_m_K": case["conductivity"],
            "volumetric_heat_source_W_m3": case["source"],
            "density_kg_m3": np.where(occupied_fluid, case["density"], np.nan),
            "dynamic_viscosity_Pa_s": np.where(occupied_fluid, case["dynamic_viscosity"], np.nan),
            "specific_heat_J_kg_K": np.where(occupied_fluid, case["specific_heat"], np.nan),
        },
    )
    parameters = [
        ("schema", "pcb-fvm-csv-1", ""),
        ("case_id", case["case_id"], ""),
        ("flow_source", case.get("flow_source", "supplied"), ""),
        ("flow_solver", case.get("flow_solver", "supplied"), ""),
        ("flow_linear_convection_fraction", case.get("linear_fraction", ""), "1"),
        ("physical_sha256", case.get("fingerprint", ""), ""),
        *((f"n{axis}", n, "1") for axis, n in zip(_AXES, shape)),
        ("density", case["density"], "kg/m3"),
        ("dynamic_viscosity", case["dynamic_viscosity"], "Pa s"),
        ("kinematic_viscosity", case["dynamic_viscosity"] / case["density"], "m2/s"),
        ("specific_heat", case["specific_heat"], "J/(kg K)"),
        ("inlet_temperature", case["inlet_temperature"], "K"),
        ("outlet_static_pressure", case["outlet_pressure"], "Pa gauge"),
        ("pressure_reference", "outlet_static_pressure", ""),
        ("cell_order", "C order on [x,y,z], zero based", ""),
        ("face_order", "x then y then z, C order within each staggered array, zero based", ""),
        ("face_normal", "owner to neighbor or out of domain; owner is the low cell for internal faces", ""),
        ("external_neighbor_id", -1, "1"),
        ("fluid_region_id", 0, "1"),
        ("thermal_advection", "first_order_upwind_on_internal_faces", ""),
        ("outlet_thermal_advection", "signed_face_flow_times_owner_sensible_enthalpy", ""),
        ("enthalpy_zero_temperature", case["inlet_temperature"], "K"),
        ("solid_contact", "ideal_contact", ""),
    ]
    keys, values, units = zip(*parameters)
    values = [_FLOAT % val if isinstance(val, (float, np.floating)) else val for val in values]
    _write(folder / "parameters.csv", {"parameter": keys, "value": values, "unit": units})
    return {
        "grid_edges.csv": sum(len(edge) for edge in edges),
        "materials.csv": rows,
        "parameters.csv": len(parameters),
    }


def _write_cells(folders, case, velocity, pressure, temperature, edges, widths):
    region = case["region"]
    labels = region.ravel()
    body = np.asarray(case["body_force"]).reshape(-1, 3)
    names = np.asarray(case["region_names"], dtype=str)
    centers = tuple((edge[1:] + edge[:-1]) / 2 for edge in edges)
    source = np.asarray(case["source"])[labels]
    temperature = temperature.ravel()
    fluid_rows = 0
    source_total = 0.0
    for ids in _batches(region.size):
        index = np.unravel_index(ids, region.shape)
        label = labels[ids]
        fluid = label == 0
        count = int(fluid.sum())
        vol = np.prod([w[i] for w, i in zip(widths, index)], axis=0)
        heat_source = source[ids] * vol
        source_total += float(heat_source.sum())
        common = {
            "cell_id": ids,
            **{f"i{a}": i for a, i in zip(_AXES, index)},
            **{f"{a}_m": c[i] for a, c, i in zip(_AXES, centers, index)},
            "volume_m3": vol,
            "region_id": label,
            "region_name": names[label],
            "fluid_cell": fluid.astype(np.int8),
            **{f"body_force_{a}_N_m3": body[ids, i] for i, a in enumerate(_AXES)},
            "volumetric_heat_source_W_m3": source[ids],
            "cell_heat_source_W": heat_source,
        }
        center = np.full((len(ids), 4), np.nan)
        center[fluid, :3] = velocity[fluid_rows : fluid_rows + count]
        center[fluid, 3] = pressure[fluid_rows : fluid_rows + count]
        fluid_rows += count
        _write(
            folders["flow"] / "cells.csv",
            {
                **common,
                **{f"u{a}_m_s": center[:, i] for i, a in enumerate(_AXES)},
                "pressure_Pa": center[:, 3],
            },
            append=bool(ids[0]),
        )
        _write(
            folders["thermal"] / "cells.csv",
            {**common, "temperature_K": temperature[ids]},
            append=bool(ids[0]),
        )
    return source_total


def _write_faces(folders, case, mac, temperature, edges, widths):
    region = case["region"]
    centers = tuple((edge[1:] + edge[:-1]) / 2 for edge in edges)
    labels = region.ravel()
    temperature = temperature.ravel()
    conductivity = np.asarray(case["conductivity"], dtype=np.float64)
    inlet_u = np.asarray(case["inlet_velocity"])
    inlet_t, capacity = float(case["inlet_temperature"]), float(case["density"] * case["specific_heat"])
    outline = {
        f"{axis}_{end}": {
            "faces": 0,
            "volume_flux_m3_s": 0.0,
            "conductive_outward_W": 0.0,
            "sensible_advective_outward_W": 0.0,
        }
        for axis in _AXES
        for end in ("min", "max")
    }
    offset = 0
    for axis, u in enumerate(mac):
        name = _AXES[axis]
        n = region.shape[axis]
        u_flat = u.ravel()
        for ids in _batches(u.size):
            index = np.unravel_index(ids, u.shape)
            face_axis = index[axis]
            lower, upper = face_axis == 0, face_axis == n
            exterior = lower | upper
            axis_sign = np.where(lower, -1, 1).astype(np.int8)
            owner_coords, neighbor_coords = list(index), list(index)
            owner_coords[axis] = np.maximum(0, face_axis - 1)
            neighbor_coords[axis] = np.minimum(face_axis, n - 1)
            owner = np.ravel_multi_index(tuple(owner_coords), region.shape)
            neighbor = np.ravel_multi_index(tuple(neighbor_coords), region.shape)
            owner_label, neighbor_label = labels[owner], labels[neighbor]
            liquid_owner, liquid_neighbor = owner_label == 0, neighbor_label == 0
            fluid_interior = ~exterior & liquid_owner & liquid_neighbor
            fluid_solid = ~exterior & (liquid_owner ^ liquid_neighbor)
            solid_interface = ~exterior & (owner_label != neighbor_label) & ~fluid_solid
            inlet = lower & (axis == 0)
            outlet = upper & (axis == 0)
            wall = (exterior & ~inlet & ~outlet & liquid_owner) | fluid_solid
            area = np.prod([w[index[i]] for i, w in enumerate(widths) if i != axis], axis=0)
            u_axis = u_flat[ids]
            normal_velocity = axis_sign * u_axis
            volume_flux = normal_velocity * area
            owner_distance = widths[axis][owner_coords[axis]] / 2
            neighbor_distance = widths[axis][neighbor_coords[axis]] / 2
            common = {
                "face_id": offset + ids,
                "axis": name,
                **{f"i{a}": i for a, i in zip(_AXES, index)},
                **{f"{a}_m": (edges[i] if i == axis else centers[i])[index[i]] for i, a in enumerate(_AXES)},
                "owner_cell_id": owner,
                "neighbor_cell_id": np.where(exterior, -1, neighbor),
                "owner_region_id": owner_label,
                "neighbor_region_id": np.where(exterior, -1, neighbor_label),
                "face_kind": np.select(
                    (exterior, fluid_solid, solid_interface),
                    ("domain_boundary", "fluid_solid_interface", "solid_solid_interface"),
                    "interior",
                ),
                "patch": np.select((lower, upper), (f"{name}_min", f"{name}_max"), ""),
                **{
                    f"normal_{a}": axis_sign if i == axis else np.zeros(len(ids), np.int8)
                    for i, a in enumerate(_AXES)
                },
                "area_m2": area,
                "owner_center_distance_m": owner_distance,
                "neighbor_center_distance_m": np.where(exterior, np.nan, neighbor_distance),
                "axis_velocity_m_s": u_axis,
                "normal_velocity_m_s": normal_velocity,
                "volume_flux_m3_s": volume_flux,
                "mass_flux_kg_s": case["density"] * volume_flux,
            }
            prescribed_u = np.full((len(ids), 3), np.nan)
            prescribed_u[wall] = 0.0
            if axis == 0:
                prescribed_u[inlet] = inlet_u[index[1][inlet], index[2][inlet]]
            append = bool(offset + ids[0])
            _write(
                folders["flow"] / "faces.csv",
                {
                    **common,
                    "velocity_bc": np.select(
                        (inlet, outlet, wall, fluid_interior),
                        ("fixed_value", "zero_normal_gradient", "no_slip", "interior"),
                        "inactive",
                    ),
                    "pressure_bc": np.select(
                        (outlet, inlet | wall, fluid_interior),
                        ("fixed_value", "zero_normal_gradient", "interior"),
                        "inactive",
                    ),
                    **{f"prescribed_u{a}_m_s": prescribed_u[:, i] for i, a in enumerate(_AXES)},
                    "prescribed_pressure_Pa": np.where(outlet, case["outlet_pressure"], np.nan),
                },
                append=append,
            )

            k_owner, k_neighbor = conductivity[owner_label], conductivity[neighbor_label]
            transfer = area / (owner_distance / k_owner + neighbor_distance / k_neighbor)
            transfer[exterior] = 0.0
            transfer[inlet] = area[inlet] * k_owner[inlet] / owner_distance[inlet]
            donor_temperature = np.where(
                exterior | (normal_velocity >= 0.0), temperature[owner], temperature[neighbor]
            )
            donor_temperature[inlet] = inlet_t
            receiver = np.where(inlet, inlet_t, temperature[neighbor])
            conducted = transfer * (temperature[owner] - receiver)
            advected = capacity * volume_flux * (donor_temperature - inlet_t)
            _write(
                folders["thermal"] / "faces.csv",
                {
                    **common,
                    "thermal_bc": np.select(
                        (inlet, outlet, exterior, fluid_solid | solid_interface),
                        ("fixed_temperature", "zero_conductive_flux", "adiabatic", "ideal_contact"),
                        "interior",
                    ),
                    "prescribed_temperature_K": np.where(inlet, inlet_t, np.nan),
                    "prescribed_conductive_flux_W_m2": np.where(exterior & ~inlet, 0.0, np.nan),
                    "conductance_W_K": transfer,
                    "conductive_heat_W": conducted,
                    "sensible_advective_heat_W": advected,
                },
                append=append,
            )
            for suffix, mask in (("min", lower), ("max", upper)):
                patch = outline[f"{name}_{suffix}"]
                patch["faces"] += int(mask.sum())
                patch["volume_flux_m3_s"] += float(volume_flux[mask].sum())
                patch["conductive_outward_W"] += float(conducted[mask].sum())
                patch["sensible_advective_outward_W"] += float(advected[mask].sum())
        offset += u.size
    return offset, outline


def export_csv(case, fields, temperature, folder):
    """写出 flow/thermal 两套 CSV，并返回各表数据行数和六个面片通量。"""
    region = case["region"]
    if np.any(region[[0, -1]] != 0) or "cut_velocity" in case:
        raise ValueError("CSV 导出使用 PCB1/2 的固定风道边界与全流体 x 开口")
    fluid_count = int(np.count_nonzero(region == 0))
    mac = tuple(
        _csv_field(fields[f"u{axis}"], tuple(n + (i == a) for i, n in enumerate(region.shape)), f"u{axis}")
        for a, axis in enumerate(_AXES)
    )
    velocity = _csv_field(fields["velocity"], (fluid_count, 3), "velocity")
    pressure = _csv_field(fields["pressure"], (fluid_count,), "pressure")
    temperature = _csv_field(temperature, region.shape, "temperature")
    edges = axes(case)
    widths = tuple(np.diff(edge) for edge in edges)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / key).exists() for key in ("flow", "thermal")):
        raise FileExistsError(f"CSV 输出已存在：{folder}")
    with TemporaryDirectory(dir=folder) as temp:
        staged = {key: Path(temp) / key for key in ("flow", "thermal")}
        rows = {}
        for key, path in staged.items():
            path.mkdir()
            rows[key] = _write_shared(path, case, edges)
        source_total = _write_cells(staged, case, velocity, pressure, temperature, edges, widths)
        faces, patch_stats = _write_faces(staged, case, mac, temperature, edges, widths)
        for key, path in staged.items():
            rows[key].update({"cells.csv": region.size, "faces.csv": faces})
            path.rename(folder / key)
    external_total = sum(
        stats["conductive_outward_W"] + stats["sensible_advective_outward_W"]
        for stats in patch_stats.values()
    )
    return {
        "schema": "pcb-fvm-csv-1",
        "rows": rows,
        "fluid_cells": fluid_count,
        "solid_cells": region.size - fluid_count,
        "patches": patch_stats,
        "total_boundary_volume_flux_m3_s": sum(stats["volume_flux_m3_s"] for stats in patch_stats.values()),
        "total_heat_source_W": source_total,
        "total_boundary_heat_outward_W": external_total,
        "heat_balance_defect_W": external_total - source_total,
    }


# ── 7. 命令行入口 ───────────────────────────────────────────


def _published(case):
    """读取旧报告的冻结流动，不打开温度文件。"""
    root = DATA / case["case_id"]
    record = json.loads((root / "reference.json").read_text(encoding="utf-8-sig"))
    files = ("velocity.npz", "flow_reference.npz")
    if record["physical_sha256"] != case["fingerprint"] or any(
        _file_sha256(root / k) != record[k] for k in files
    ):
        raise ValueError("已发布的流动参考文件或物理指纹不匹配")
    with np.load(root / files[0], allow_pickle=False) as mac, np.load(
        root / files[1], allow_pickle=False
    ) as uvp:
        fields = {k: mac[k] for k in ("ux", "uy", "uz")}
        fields.update(velocity=uvp["velocity_m_s"], pressure=uvp["pressure_Pa"].reshape(-1))
    return fields, dict(source="published_flow", solver=record["flow"], sha256={k: record[k] for k in files})


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--case", default="pcb1", choices=tuple(_YAML_BASELINES), type=str.lower)
    source.add_argument("--config", type=Path, help="外部 YAML 参数文件，可独立于项目")
    p.add_argument("--output", type=Path, help="新建输出目录，默认按算例及时间命名")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--backend",
        choices=("auto", "openfoam", "archive", "published", "mac"),
        default="auto",
        help="auto 优先调用 simpleFoam，否则尝试 archive。archive 和 published 均需另备历史参考文件。",
    )
    group.add_argument("--from-openfoam", type=Path, help="导入用本脚本生成且已求解的原生目录，需有 log.simpleFoam")
    group.add_argument("--prepare-only", action="store_true", help="只生成 OpenFOAM 输入到输出目录的 openfoam/ 下")
    p.add_argument("--simplefoam", default="simpleFoam", help="OpenFOAM v1906 simpleFoam 命令名或路径")
    p.add_argument("--csv", action="store_true", help="额外写出 csv/flow 和 csv/thermal 两套完整 CSV")
    a = p.parse_args(argv)
    if a.prepare_only and a.csv:
        p.error("--prepare-only 不产生参考场，无法导出 CSV")
    if a.simplefoam != "simpleFoam" and (
        a.from_openfoam or a.prepare_only or a.backend not in ("auto", "openfoam")
    ):
        p.error("--simplefoam 只适用于调用外部求解器")
    if a.from_openfoam:
        a.backend = "import"
    elif a.prepare_only:
        a.backend = "prepare"
    elif a.backend == "auto":
        if a.simplefoam != "simpleFoam" or _find_solver(a.simplefoam):
            a.backend = "openfoam"
        else:
            a.backend = "archive"
            print("未找到 simpleFoam，尝试读取本地 OpenFOAM 归档（需另行提供）。", flush=True)
    if a.backend == "openfoam" and not _find_solver(a.simplefoam):
        p.error(f"找不到 {a.simplefoam}，请先激活 OpenFOAM v1906 环境。均匀网格可显式选择 --backend mac")
    return a


def generate(a):
    t0 = perf_counter()
    config = (a.config or DATA / a.case / "parameters.yaml").resolve()
    case = build_case(a.case, config)
    name = case["case_id"]
    meta = case["meta"]
    if a.backend in ("archive", "published"):
        registered = _YAML_BASELINES.get(case["profile"])
        if (
            not registered
            or case["fingerprint"] != registered[0]
            or meta["linear_convection_fraction"] != registered[3]
            or meta["max_steady_iterations"] != _ITERATIONS
        ):
            raise ValueError("已修改参数或求解设置，禁止使用旧参考。请配置 OpenFOAM v1906 或在均匀网格上选择 --backend mac")
        if a.backend == "archive":
            root = DATA / "openfoam_archive" / name
            required = ("case_protocol.json", "status.json", "log.simpleFoam",
                        "fields/sha256.txt", "fields/time.txt", *(f"fields/{k}" for k in _FIELDS))
        else:
            root = DATA / name
            required = ("reference.json", "velocity.npz", "flow_reference.npz")
        missing = [f for f in required if not (root / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"--backend {a.backend} 需要另备参考文件，{root} 缺少 {', '.join(missing)}。"
                "可配置 OpenFOAM v1906 重新求解，或在均匀网格上使用 --backend mac。"
            )
    base = config.parent if a.config else DATA
    out = (a.output or base / "generated" / (name + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))).resolve()
    if out.exists():
        raise FileExistsError(f"输出目录已存在，请换用新目录 {out}")
    print(f"{name} / {case['region'].shape} / {a.backend} / {out}", flush=True)
    out.mkdir(parents=True)
    shutil.copyfile(config, out / "parameters.yaml")
    if a.backend == "prepare":
        prepare(case, out / "openfoam")
        print("已生成 OpenFOAM 输入，未开始求解。")
        return out / "openfoam"
    print("[1/2] 流场 U、p 与守恒面通量", flush=True)
    if a.backend == "openfoam":
        fields, flow = solve_openfoam(case, out / "openfoam", a.simplefoam)
    elif a.backend in ("archive", "import"):
        fields, flow = read_solution(case, a.from_openfoam or DATA / "openfoam_archive" / name)
    elif a.backend == "mac":
        fields, flow = solve_mac(case, out)
    elif a.backend == "published":
        fields, flow = _published(case)
    else:
        raise ValueError(a.backend)

    print("[2/2] 冻结法向面速度，求解含固体体热源的共轭传热 FVM", flush=True)
    temperature, heat = solve_heat(case, fields)
    summary = dict(
        case_id=name,
        backend=a.backend,
        physical_sha256=case["fingerprint"],
        parameters_sha256=_file_sha256(out / "parameters.yaml"),
        flow_recomputed=a.backend in ("openfoam", "mac"),
        thermal_recomputed=True,
        flow=flow,
        thermal=heat,
    )
    with TemporaryDirectory(dir=out) as td:
        tmp = Path(td) / "case.h5"
        export_h5(tmp, case, fields, temperature, summary)
        tmp.rename(out / "case.h5")
    summary["h5_sha256"] = _file_sha256(out / "case.h5")
    if a.csv:
        print("导出逐格和逐面 CSV", flush=True)
        native = a.backend == "mac" or (a.backend == "published" and name == "pcb2")
        csv_case = dict(
            case,
            flow_source=a.backend,
            flow_solver="MAC FVM" if native else "OpenFOAM v1906 simpleFoam",
            linear_fraction=meta["linear_convection_fraction"],
        )
        summary["csv"] = export_csv(csv_case, fields, temperature, out / "csv")
    summary["elapsed_seconds"] = perf_counter() - t0
    _write_json(out / "summary.json", summary)
    print(f"峰温 {temperature.max():.8f} K，净热平衡缺陷 {heat['heat_balance']['defect_W']:.4g} W")
    print(out / "case.h5")
    return out / "case.h5"


if __name__ == "__main__":
    generate(options())
