"""记录温度权重与材料、网格和上游 MAC 面速度的对应关系。"""
from __future__ import annotations

from hashlib import sha256
import io
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from ..caseio import digest


MAC_KEYS = ("ux", "uy", "uz")
FORMAT = "pcb-temperature-weights-1"


def board_id(case):
    """优先使用显式板号，无板号时尝试规范的 PCB 材料名。"""
    names = case["region_names"]
    chosen = case["meta"].get("board_region_id")
    if chosen is not None:
        if type(chosen) is not int or not 1 <= chosen < len(names):
            raise ValueError("board_region_id 须指向一个固体区域")
        return chosen
    return next((i for i, name in enumerate(names[1:], 1) if name.casefold() == "pcb"), None)


def case_digest(case):
    """把影响温度网络的板标识和统一工况摘要共同写入绑定。"""
    return sha256(f"{digest(case)};board={board_id(case)}".encode("ascii")).hexdigest()


def mac_digest(velocity):
    """按 x/y/z 顺序对原生双精度面数组摘要，含每组面形状。"""
    result = sha256()
    for arr in velocity:
        data = np.asarray(arr, dtype="<f8", order="C")
        result.update(np.asarray(data.shape, dtype="<i8").tobytes())
        result.update(memoryview(data).cast("B"))
    return result.hexdigest()


def packed_velocity(velocity):
    """压缩保存只用于跨平台一致性核验的单精度 MAC 数据。"""
    stream = io.BytesIO()
    np.savez_compressed(stream, **{key: a.astype("<f4") for key, a in zip(MAC_KEYS, velocity, strict=True)})
    return torch.from_numpy(np.frombuffer(stream.getbuffer(), dtype=np.uint8).copy())


def read_weights(path, case):
    """读取同一物理工况的检查点，可用于初始化采用新 MAC 的训练。"""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT or state.get("case_sha256") != case_digest(case):
        raise ValueError("温度权重与当前物理工况、网格或版本不一致")
    return state


def load_weights(path, case, velocity):
    """推理时校验 MAC 绑定，允许跨平台重放的舍入级差异。"""
    state = read_weights(path, case)
    if state["mac_sha256"] == mac_digest(velocity):
        return state, {"match": "exact_digest"}
    binding = state.get("packed_velocity_binding")
    if binding is None:
        raise ValueError("温度权重要求与训练一致的上游 MAC 面场")
    max_difference = 0.0
    with np.load(io.BytesIO(binding.numpy().tobytes()), allow_pickle=False) as expected:
        for key, component in zip(MAC_KEYS, velocity, strict=True):
            expected_component = expected[key]
            if component.shape != expected_component.shape or not np.allclose(
                component, expected_component, atol=2e-6, rtol=2e-5
            ):
                raise ValueError("耦合 MAC 的逐面差异超过跨平台重放容差")
            max_difference = max(max_difference, float(np.max(np.abs(component - expected_component))))
    return state, {"match": "floating_point_replay", "maximum_face_difference_m_s": max_difference}


def file_digest(path):
    """计算初始化权重文件的 SHA-256。"""
    result = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save_weights(path, state):
    """原子写入温度检查点。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
