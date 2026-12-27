"""带物理标记的点集 → 固定正交控制体、入口面数据与材料掩码。坐标均为 m。"""

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import label
from scipy.spatial import cKDTree, QhullError
from .caseio import EDGES, validate


def choose_edges(m, p):
    """以面积占比大的界面为锚点，保留薄层，再按空间跨度与点集密度细分。"""
    bounds = np.array(m["outer_bounds_m"], float)
    shape = m["target_shape"]
    xyz, owner = p["face_xyz"], p["owner"]
    areas, normals = p["area"], p["normal"]
    samples = p["xyz"]
    edges = []
    for a, n in enumerate(shape):
        lo, hi = bounds[:, a]
        h = (hi - lo) / n
        anchors = [lo, hi]
        candidates = []
        # 可选薄件/窄缝保护面也参与其余几何的自适应加密。
        for plane in m.get("refinement_planes", {}).get("xyz"[a], []):
            if not lo < plane < hi:
                raise ValueError("加密面超出计算域")
            candidates.append((np.inf, plane))
        for rid in np.unique(owner):
            if rid == 0:
                continue
            for sign in (-1, 1):
                take = (owner == rid) & (normals[:, a] * sign > 0.97)
                if not take.any():
                    continue
                levels, ids = np.unique(xyz[take, a].round(8), return_inverse=True)
                w = np.bincount(ids, weights=areas[take])
                for i in np.flatnonzero(w >= 0.075 * w.sum()):
                    priority = (
                        100 if m["materials"][int(rid)].get("Q") or m["materials"][int(rid)].get("P") else 1
                    )
                    candidates.append((priority * w[i], levels[i]))
        for w, x in sorted(candidates, reverse=True):
            if lo < x < hi and np.min(np.abs(np.array(anchors) - x)) > h * 0.050:
                anchors.append(x)
            if len(anchors) >= n + 1:
                break
        anchors.sort()
        # 介面聚集处及空气采样密集处优先裂分，二分保持已发现的边界。
        while len(anchors) < n + 1:
            line = np.asarray(anchors)
            widths = np.diff(line)
            counts = np.histogram(samples[:, a], line)[0]
            proximity = np.histogram(xyz[:, a], line, weights=areas * abs(normals[:, a]))[0]
            density = np.sqrt(counts / (counts.max() + 1))
            importance = np.sqrt(proximity / (proximity.max() + 1e-20))
            score = widths * (1.0 + 0.45 * density + 0.8 * importance)
            i = int(score.argmax())
            anchors.insert(i + 1, 0.5 * (line[i] + line[i + 1]))
        edges.append(np.asarray(anchors))
    return tuple(edges)


def classify(m, p, centers):
    """按各区域有向表面局部切平面判断内外，用体内点消解相邻区域的归属冲突。"""
    r = np.zeros(len(centers), np.int32)
    best = np.full(len(r), np.inf)
    for rid, name in enumerate(m["region_names"][1:], 1):
        active = (p["owner"] == rid) | (p["neighbor"] == rid)
        cloud = p["xyz"][p["region"] == rid]
        if not active.any() or not len(cloud):
            raise ValueError(f"{name} 缺少体内点或边界点")
        x = p["face_xyz"][active]
        n = p["normal"][active] * np.where(p["owner"][active] == rid, 1.0, -1.0)[:, None]
        # 在离散样点不能覆盖棱角时，以面元等效半径扩大切向检索范围。
        all_xyz = np.concatenate((x, cloud))
        delta = 0.5 * np.sqrt(p["area"][active])[:, None] * np.sqrt(np.maximum(0.0, 1 - n * n))
        lo = np.minimum((x - delta).min(0), all_xyz.min(0))
        hi = np.maximum((x + delta).max(0), all_xyz.max(0))
        for a in range(3):
            for sign, bound, fun in ((1, hi, np.max), (-1, lo, np.min)):
                mask = n[:, a] * sign > 0.99999
                if mask.any() and sign * (fun(x[mask, a]) - fun(all_xyz[:, a])) >= -1e-8:
                    bound[a] = fun(all_xyz[:, a])
        ids = np.flatnonzero(((centers >= lo) & (centers <= hi)).all(axis=1))
        if not ids.size:
            raise ValueError(f"{name} 在当前网格消失，请加密")
        z = centers[ids]
        distances, face = cKDTree(x).query(z)
        inside = np.sum((z - x[face]) * n[face], axis=1) < 0
        distance = cKDTree(cloud).query(z)[0]
        # 排除同一材料包含多个离散部件时，外推切平面在远离材料处产生的假阳性。
        local = np.sqrt(p["area"][active][face])
        inside &= (distance <= np.maximum(2 * local, 1.4 * distances)) & (distance < best[ids])
        r[ids[inside]] = rid
        best[ids[inside]] = distance[inside]
    return r


def inlet_on_grid(p, axes, fluid):
    """入口面场用二维线性插值，边缘用最近样本。仅校正法向离散通量。"""
    u = np.asarray(p["inlet_velocity"], float)
    x = np.asarray(p["inlet_yz"], float)
    w = np.asarray(p["inlet_area"], float)
    if x.shape != (len(u), 2) or u.shape != (len(w), 3) or w.ndim != 1 or not len(w) or np.any(w <= 0):
        raise ValueError("入口需非空的 [M,2] 坐标、[M,3] 速度及 [M] 正面积")
    centers = [(a[1:] + a[:-1]) * 0.5 for a in axes[1:]]
    target = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1)
    near = cKDTree(x).query(target)[1]
    try:
        v = LinearNDInterpolator(x, u)(target)
        missing = ~np.isfinite(v).all(axis=2)
        v[missing] = u[near[missing]]
    except (QhullError, ValueError):
        v = u[near]
    v[~fluid] = 0
    area = np.outer(*map(np.diff, axes[1:]))
    if np.any(
        (x < np.array([a[0] for a in axes[1:]]) - 1e-10) | (x > np.array([a[-1] for a in axes[1:]]) + 1e-10)
    ):
        raise ValueError("入口采样点落在外域以外")
    if not np.isclose(area[fluid].sum(), w.sum(), rtol=0.02, atol=1.0e-15):
        raise ValueError("入口面点覆盖面积与网格有效开口面积不一致，请检查标记并加密网格")
    q = float(w @ u[:, 0])
    mapped = float((area * v[:, :, 0]).sum())
    if not np.isfinite([q, mapped]).all() or min(q, mapped) <= 0:
        raise ValueError("入口样本或网格投影后的净流量非正")
    v[:, :, 0] *= q / mapped
    return v, dict(
        input_m3_s=q,
        interpolated_m3_s=mapped,
        imposed_m3_s=float((area * v[:, :, 0]).sum()),
        normal_factor=q / mapped,
    )


def discretize(meta, p, edges=None):
    """所有网格选择在训练前完成，同一输入可重复获得同一物理指纹。"""
    m = dict(meta)
    m["region_names"] = list(meta["region_names"])
    m["materials"] = list(meta["materials"])
    for name in (
        "xyz",
        "region",
        "face_xyz",
        "normal",
        "owner",
        "neighbor",
        "area",
        "inlet_yz",
        "inlet_velocity",
        "inlet_area",
    ):
        if name not in p or not np.isfinite(p[name]).all():
            raise ValueError(f"缺少有限的 points/{name}")
    bounds = np.asarray(m["outer_bounds_m"], float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("outer_bounds_m 需要两组三维递增坐标")
    if edges is None and (len(m["target_shape"]) != 3 or min(m["target_shape"]) < 2):
        raise ValueError("target_shape 每轴须至少两个单元")
    n_regions = len(m["region_names"])
    for k in ("owner", "neighbor", "region"):
        if p[k].ndim != 1 or p[k].dtype.kind not in "iu" or (p[k] < 0).any() or (p[k] >= n_regions).any():
            raise ValueError("点集的区域编号越界 " + k)
    nf = len(p["area"])
    if (
        p["xyz"].shape != (len(p["region"]), 3)
        or p["normal"].shape != (nf, 3)
        or p["face_xyz"].shape != (nf, 3)
        or p["area"].shape != (nf,)
        or p["owner"].shape != (nf,)
        or p["neighbor"].shape != (nf,)
    ):
        raise ValueError("点集字段形状不一致")
    if not np.allclose(np.linalg.norm(p["normal"], axis=1), 1, atol=1e-5) or (p["area"] <= 0).any():
        raise ValueError("界面必须使用单位法向与正面积")
    if edges is None:
        edges = choose_edges(m, p)
    if any(
        a.ndim != 1
        or len(a) < 3
        or not np.isfinite(a).all()
        or np.any(np.diff(a) <= 0)
        or not np.allclose(a[[0, -1]], bounds[:, i], atol=1.0e-12, rtol=0)
        for i, a in enumerate(edges)
    ):
        raise ValueError("显式网格坐标必须递增且与点集外域一致")
    shape = tuple(len(a) - 1 for a in edges)
    centers = np.stack(np.meshgrid(*[(a[:-1] + a[1:]) / 2 for a in edges], indexing="ij"), axis=-1)
    region = classify(m, p, centers.reshape(-1, 3)).reshape(shape)
    # 统计材料中心与重建后标签的冲突，采样点靠近阶梯面时可能存在偏差。
    inside = ((p["xyz"] >= bounds[0]) & (p["xyz"] <= bounds[1])).all(axis=1)
    if np.any(~inside & (p["region"] != 0)):
        raise ValueError("固体体内点超出计算外域，请检查 mm/m 和坐标系")
    index = tuple(
        np.clip(np.searchsorted(a, p["xyz"][inside, i], side="right") - 1, 0, len(a) - 2)
        for i, a in enumerate(edges)
    )
    selected = p["region"][inside]
    mislabel = region[index] != selected
    m["point_coverage"] = {
        "outside": int((~inside).sum()),
        "inside": int(inside.sum()),
        "mismatch_by_region": np.bincount(selected[mislabel], minlength=n_regions).tolist(),
        "sample_count_by_region": np.bincount(selected, minlength=n_regions).tolist(),
    }
    fluid, components = label(region == 0)
    if not (fluid[0].any() and fluid[-1].any()):
        raise ValueError("网格离散后缺少入口或出口")
    if components > 1:
        counts = np.bincount(fluid.ravel())[1:]
        flowing = np.flatnonzero(np.bincount(fluid[0].ravel())[1:])[0] + 1
        trapped = (fluid != 0) & (fluid != flowing)
        if (
            m.get("sealed_air") != "conductive"
            or np.any(trapped[[0, -1]])
            or np.any(trapped[:, [0, -1]])
            or np.any(trapped[:, :, [0, -1]])
        ):
            raise ValueError(f"发现 {components} 个不连通流体区，单元数 {counts.tolist()}。检查窄缝、封闭腔体和网格分辨率")
        # 显式启用时按静止空气导热，保留其热阻，避免封闭腔产生无压力基准的自由度。
        region[trapped] = len(m["materials"])
        m["region_names"].append("sealed_air_conduction")
        m["materials"].append(dict(k=m["materials"][0]["k"], Q=0.0))
        m["sealed_cell_count"] = int(trapped.sum())
    volume = np.einsum("i,j,k->ijk", *map(np.diff, edges))
    names = m["region_names"]
    v = np.bincount(region.ravel(), weights=volume.ravel(), minlength=len(names))
    if (v <= 0).any():
        raise ValueError("当前网格丢失区域，请加密 " + str([name for name, x in zip(names, v) if not x]))
    q = []
    for name, vol, item in zip(names, v, m["materials"], strict=True):
        if item.get("Q") is not None:
            value = item["Q"]
            if item.get("P") is not None and not np.isclose(value * vol, item["P"], rtol=1.0e-4):
                raise ValueError(f"{name} 给定的 Q 与 P 在当前体积不相符")
        elif item.get("P") is not None:
            value = item["P"] / vol
        else:
            raise ValueError(f"{name} 缺少 Q 和 P，非发热区也须显式给零")
        q.append(value)
    k = [row["k"] for row in m["materials"]]
    inlet, flux = inlet_on_grid(p, edges, region[0] == 0)
    m["inlet_flux"] = flux
    m["mean_inlet_velocity_m_s"] = (
        flux["input_m3_s"] / np.outer(*map(np.diff, edges[1:]))[region[0] == 0].sum()
    )
    m["region_volumes_m3"] = v.tolist()
    m["grid_shape"] = list(shape)
    m["geometry"] = []
    contact = {}
    for axis in range(3):
        side1, side2 = np.moveaxis(region, axis, 0)[:-1], np.moveaxis(region, axis, 0)[1:]
        mask = side1 != side2
        area = np.outer(*(np.diff(a) for i, a in enumerate(edges) if i != axis))
        codes = np.minimum(side1, side2) * len(names) + np.maximum(side1, side2)
        totals = np.bincount(codes[mask], weights=np.broadcast_to(area, codes.shape)[mask])
        for pair in np.nonzero(totals)[0]:
            key = ":".join(map(str, divmod(int(pair), len(names))))
            contact[key] = contact.get(key, 0.0) + float(totals[pair])
    m["interface_area_m2"] = contact
    report = m.get("conversion", {}).get("geometry_checks", {})
    m["geometry_comparison"] = {}
    for name, origin in report.items():
        i = names.index(name)
        area = sum(value for pair, value in contact.items() if str(i) in pair.split(":"))
        m["geometry_comparison"][name] = dict(
            discrete_volume_m3=float(v[i]),
            volume_relative_change=float(v[i] / origin["source_volume_m3"] - 1),
            discrete_internal_area_m2=area,
            area_relative_change=area / origin["source_area_m2"] - 1,
            connected_parts=int(label(region == i)[1]),
        )
    for i, name in enumerate(names[1:], 1):
        idx = np.where(region == i)
        bbox = [
            [float(a[fun(ids) + shift]) for a, ids in zip(edges, idx)]
            for fun, shift in ((np.min, 0), (np.max, 1))
        ]
        m["geometry"].append(dict(name=name, bounds_m=bbox, conductivity_W_m_K=k[i]))
    c = dict(zip(EDGES, edges))
    c.update(
        meta=m,
        case_id=m["case_id"],
        profile="generic",
        region=region,
        fluid_mask=region == 0,
        region_names=names,
        conductivity=np.array(k, float),
        source=np.array(q, float),
        density=m["density_kg_m3"],
        specific_heat=m["specific_heat_J_kgK"],
        dynamic_viscosity=m["dynamic_viscosity_Pa_s"],
        inlet_temperature=m.get("inlet_temperature_K"),
        inlet_velocity=inlet,
        outlet_pressure=float(m["outlet_pressure_Pa"]),
        body_force=np.zeros((*shape, 3)),
    )
    validate(c, c["inlet_temperature"] is not None)
    return c
