"""统一物理 H5 入口。求解器只读取列出的物理字段，独立评分另行访问参考文件。"""
from pathlib import Path
import hashlib
import json
import re

import h5py
import numpy as np
from scipy.ndimage import label

POINT_KEYS = (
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
)
UNITS = {"grid/" + k + "_edges": "m" for k in "xyz"}
UNITS.update(
    {
        "flow/inlet_velocity": "m/s",
        "flow/outlet_pressure": "Pa",
        "flow/body_force": "N/m^3",
        "materials/source": "W/m^3",
        "materials/conductivity": "W/(m K)",
    }
)
EDGES = tuple(f"{a}_edges" for a in "xyz")
BC = dict(
    x_min="inlet_temperature",
    x_max="zero_conductive_flux",
    transverse="adiabatic",
    interfaces="ideal_contact",
)


CUTS = ("y_min", "y_max", "z_min", "z_max")
CUT_MODEL = "open_cuts_inflow_at_inlet_temperature_v1"


def axes(c):
    return tuple(c[k] for k in EDGES)


def volumes(c):
    return np.einsum("i,j,k->ijk", *(np.diff(a) for a in axes(c)))


def solid_mask(c):
    """相别统计只计真实固体。屏蔽罩内的静止空气仍单列为材料区域。"""
    mask = c["region"] != 0
    names = c.get("region_names", [])
    if "sealed_air_conduction" in names:
        mask &= c["region"] != names.index("sealed_air_conduction")
    return mask


# 随包模型冻结时的 profile 参与了物理指纹计算。只在校验边界使用历史代号。
CHECKPOINT_PROFILES = {"pcb1": "pcb3", "pcb2": "pcb4"}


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
            value = CHECKPOINT_PROFILES.get(value, value)
        a = np.ascontiguousarray(value)
        if a.dtype.hasobject:
            h.update(repr(value).encode())
        else:
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
    if "cut_velocity" in c:
        h.update(CUT_MODEL.encode())
        for data in [c["cut_velocity"][s] for s in CUTS] + [c["outlet_profile"]]:
            h.update(np.asarray(data, dtype="<f8").tobytes())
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
    if "cut_velocity" in c or "outlet_profile" in c or "open_boundary_model" in c["meta"]:
        if (
            c["meta"].get("open_boundary_model") != CUT_MODEL
            or c["profile"] != "generic"
            or set(c.get("cut_velocity", {})) != set(CUTS)
            or "outlet_profile" not in c
        ):
            raise ValueError("开放截域须给定四侧速度和出口静压场，使用 generic")
        for key in CUTS:
            a = "xyz".index(key[0])
            mask = np.take(fluid, 0 if key.endswith("min") else -1, axis=a)
            v = np.asarray(c["cut_velocity"][key])
            if v.shape != (*mask.shape, 3) or not np.isfinite(v).all() or np.any(v[~mask]):
                raise ValueError(f"{key} 需要两切向坐标上的三分量速度，固体上为零")
        po = c["outlet_profile"]
        area = np.outer(np.diff(c["y_edges"]), np.diff(c["z_edges"]))
        if (
            po.shape != area.shape
            or not np.isfinite(po).all()
            or not np.isclose(np.average(po, weights=area * fluid[-1]), c["outlet_pressure"], atol=1e-10)
        ):
            raise ValueError("出口静压场应与有效面积加权均值一致")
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


def load_case(path, *, require_heat=True):
    path = Path(path)
    if path.is_dir():
        path = path / "case.h5"
    with h5py.File(path, "r") as f:
        version = f.attrs.get("schema_version", "")
        if version != "pcb-cht-1":
            raise ValueError(f"不支持 H5 格式 {version!r}，预期 pcb-cht-1")
        for key, unit in UNITS.items():
            if key in f and f[key].attrs.get("unit", unit) != unit:
                raise ValueError(f"{key} 单位应为 {unit}")
        m = json.loads(f["metadata_json"].asstr()[()])
        if "grid/region" not in f:
            from .mesh import discretize

            c = discretize(
                m,
                {k: f["points"][k][()] for k in POINT_KEYS if k in f["points"]},
                tuple(f["grid/" + n][()] for n in EDGES) if "grid" in f else None,
            )
        else:
            c = {k: f["grid/" + k][()].astype("f8") for k in EDGES}
            c.update(
                meta=m,
                case_id=m["case_id"],
                profile=m.get("profile", "generic"),
                region=f["grid/region"][()],
                region_names=m["region_names"],
                conductivity=f["materials/conductivity"][()],
                source=f["materials/source"][()],
                density=m["density_kg_m3"],
                specific_heat=m["specific_heat_J_kgK"],
                dynamic_viscosity=m["dynamic_viscosity_Pa_s"],
                inlet_temperature=m.get("inlet_temperature_K"),
                inlet_velocity=f["flow/inlet_velocity"][()],
                outlet_pressure=float(f["flow/outlet_pressure"][()]),
                body_force=f["flow/body_force"][()],
            )
        if "flow/cut_velocity" in f or "flow/outlet_profile" in f:
            if "grid/region" not in f:
                raise ValueError("开放截域需要已离散的物理网格")
            for key, unit in [("outlet_profile", "Pa"), *(("cut_velocity/" + k, "m/s") for k in CUTS)]:
                if "flow/" + key not in f or f["flow/" + key].attrs.get("unit") != unit:
                    raise ValueError(f"缺少 flow/{key} 或单位不为 {unit}")
            c["cut_velocity"] = {s: f["flow/cut_velocity/" + s][()] for s in CUTS}
            c["outlet_profile"] = f["flow/outlet_profile"][()]
    c["fluid_mask"] = c["region"] == 0
    validate(c, require_heat)
    c["fingerprint"] = digest(c)
    return c


def save_case(path, c, points=None):
    """以 SI 量写物理输入。点集可选，存在时仍以 grid 为求解几何。"""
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
        if "cut_velocity" in c:
            for key in CUTS:
                put("flow/cut_velocity/" + key, c["cut_velocity"][key], "m/s")
            put("flow/outlet_profile", c["outlet_profile"], "Pa")
        if points is not None:
            for k, v in points.items():
                f.create_dataset("points/" + k, data=v, compression="gzip", compression_opts=1)
