"""独立评分或已知流场模式的 H5 参考字段访问。两阶段网络不调用此处。"""
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np


def array_sha256(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def has_bundle(path):
    path = Path(path)
    if path.is_dir():
        path = path / "case.h5"
    if not path.is_file() or not h5py.is_hdf5(path):
        return False
    with h5py.File(path, "r") as f:
        return "reference" in f and f["reference"].attrs.get("format") == "pcb-fvm-1"


def read_reference(path, case, part):
    """按用途仅读取一组字段，核对工况指纹、单位与逐数组校验和。"""
    expected = {
        "mac": {k: "m/s" for k in ("ux", "uy", "uz")},
        "centers": {"coords_m": "m", "volume_m3": "m^3", "velocity_m_s": "m/s", "pressure_Pa": "Pa"},
        "temperature": {"temperature": "K"},
    }[part]
    result = {}
    with h5py.File(path, "r") as f:
        ref = f["reference"]
        if ref.attrs.get("format") != "pcb-fvm-1" or ref.attrs.get("physical_sha256") != case["fingerprint"]:
            raise ValueError("参考场与所选物理工况不匹配")
        for key, unit in expected.items():
            ds = ref[key if part == "temperature" else "flow/" + key]
            data = ds[()]
            if (
                ds.attrs.get("unit") != unit
                or ds.attrs.get("sha256") != array_sha256(data)
                or not np.isfinite(data).all()
            ):
                raise ValueError(f"{key} 参考数据单位、内容或摘要错误")
            result[key] = data
    return result if part != "temperature" else result["temperature"]
