"""独立的稳态共轭温度训练与推理入口。"""
from __future__ import annotations

from time import monotonic

import numpy as np
import torch

from ..caseio import axes, validate
from ._geometry import wall_distances
from ._network import DiscreteResidual, NeuralTemperature, power_scale
from ._operator import PhysicalCase, aligned_mac, assemble_operator
from ._state import (
    FORMAT,
    MAC_KEYS,
    board_id,
    case_digest,
    file_digest,
    load_weights,
    mac_digest,
    packed_velocity,
    read_weights,
    save_weights,
)


WIDTH, BAND, LEARNING_RATE = 48, 3, 0.002
WEIGHTS = {"direction": 0, "local": 0.1, "regional": 0.015, "segment": 0.015}


def _physics(case, velocity):
    """从纯物理字典和显式 MAC 面速度装配训练和推理共用的 SG 算子。"""
    validate(case, require_heat=True)
    regions = case["region"]
    if len(case["region_names"]) < 2:
        raise ValueError("共轭温度网络需要流体和至少一个固体区域")
    components = tuple(velocity[key] for key in MAC_KEYS)
    mac = tuple(values.copy() for values in aligned_mac(regions, components))
    metadata = {
        "region_names": case["region_names"],
        "density_kg_m3": case["density"],
        "specific_heat_J_kgK": case["specific_heat"],
        "inlet_temperature_K": case["inlet_temperature"],
    }
    config = PhysicalCase(
        axes(case), regions, case["conductivity"], case["source"], mac, metadata,
        open_cut_boundaries="cut_velocity" in case,
    )
    operator = assemble_operator(
        config, advection="sg", allow_solid_ends=True, allow_inlet_outflow=case["profile"] == "generic"
    )
    return operator, mac


def _normalization(operator):
    """从排出热容流率、通道尺寸和湿壁面积计算物理温标。"""
    case = operator.case
    spans = tuple(np.ptp(edge) for edge in case.edges)
    flow_capacity = operator.exhaust_capacity
    if flow_capacity <= 0.0:
        raise ValueError("本共轭网络需要正的排出热容流率")
    wetted_area = 0.0
    for axis in range(3):
        labels = np.moveaxis(case.regions, axis, 0)
        area = np.multiply.outer(*(np.diff(edge) for i, edge in enumerate(case.edges) if i != axis))
        wetted_area += float(np.sum(((labels[:-1] == 0) ^ (labels[1:] == 0)) * area))
    if wetted_area <= 0.0:
        raise ValueError("材料网格中缺少连通流固界面")
    k_air = case.conductivity[0]
    length = float(np.sqrt(k_air * spans[0] * (spans[1] * spans[2]) / flow_capacity))
    scale = float(max(1.0, power_scale(operator) * length / (k_air * wetted_area)))
    return scale, length


def _model(operator, device, norm):
    """保留基准模型尺寸和局部坐标编码，实体包围盒只用于坐标归一化。"""
    case = operator.case
    boxes = []
    for region in range(1, len(case.conductivity)):
        bounds = case.cell_bounds(np.argwhere(case.regions == region))
        boxes.append(np.stack((bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0))))
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    scale, length = norm
    return NeuralTemperature(case, np.asarray(boxes), scale, length, WIDTH, BAND, 0.0).to(
        device=device, dtype=dtype
    )


def _device(device):
    """解析执行设备，自动模式优先使用第一张 CUDA 卡。"""
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def _distances(case, operator):
    """基准沿用训练时几何编码，新布局使用实际材料交界面。"""
    if case["profile"] != "generic":
        return None
    centers = operator.centers[operator.case.regions.ravel() == 0]
    return wall_distances(operator.case, centers, board_id(case))


@torch.no_grad()
def _measure(residual, model):
    """对当前权重记录守恒损失、能量收支和流向分段功率。"""
    loss = {key: float(value) for key, value in residual.loss(model, WEIGHTS).items()}
    if not np.isfinite(list(loss.values())).all():
        raise FloatingPointError("温度训练残差产生非有限值")
    rise = residual.predict(model)
    _, slabs = residual.moments(residual.apply(rise) - residual.source)
    return {
        "loss": loss,
        "power": residual.operator.power_audit(rise.cpu().double().numpy()),
        "segment_defect_W": slabs.cpu().tolist(),
    }


def train(case, velocity, path, *, steps=6000, device="cpu", init=None, seed=42, log_every=200):
    """用已固定面速度和物理残差训练，保存终点并返回 JSON 可序列化统计。"""
    if min(steps, log_every) <= 0:
        raise ValueError("温度训练步数与记录周期必须为正")
    operator, mac = _physics(case, velocity)
    mac_hash = mac_digest(mac)
    device = _device(device)
    device_ids = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    old_threads = torch.get_num_threads()
    torch.set_num_threads(min(old_threads, 4))
    try:
        with torch.random.fork_rng(devices=device_ids):
            torch.default_generator.manual_seed(seed)
            if device_ids:
                torch.cuda.manual_seed_all(seed)
            state = read_weights(init, case) if init is not None else None
            same_mac = state is not None and state["mac_sha256"] == mac_hash
            norm = (
                (state["temperature_scale_K"], state["boundary_layer_m"])
                if same_mac
                else _normalization(operator)
            )
            model = _model(operator, device, norm)
            warm_start = None
            if state is not None:
                # 新流场决定温标与坐标特征，只继承温度网络的可训练参数。
                parameters = model.state_dict()
                parameters.update({name: state["model"][name] for name, _ in model.named_parameters()})
                model.load_state_dict(parameters)
                warm_start = {
                    "checkpoint_sha256": file_digest(init),
                    "step": int(state["step"]),
                    "source_mac_sha256": state["mac_sha256"],
                    "current_mac_sha256": mac_hash,
                }
            residual = DiscreteResidual(
                operator, model, device, model.lower.dtype, True, _distances(case, operator)
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            history = []
            started = monotonic()
            for step in range(steps + 1):
                if step:
                    optimizer.zero_grad(set_to_none=True)
                    residual.loss(model, WEIGHTS)["total"].backward()
                    optimizer.step()
                if step % log_every == 0 or step == steps:
                    item = {
                        "step": step,
                        **_measure(residual, model),
                        "elapsed_seconds": monotonic() - started,
                    }
                    history.append(item)
                    print(
                        f"[thermal] {case['case_id']} {step}/{steps} loss={item['loss']['total']:.5g} "
                        f"outward={item['power']['external_outward_W']:.5g} W",
                        flush=True,
                    )
            stats = {
                "case_id": case["case_id"],
                "steps": steps,
                "seed": seed,
                "device": str(device),
                "width": WIDTH,
                "band": BAND,
                "lr": LEARNING_RATE,
                "weights": WEIGHTS.copy(),
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "history": history,
                "warm_start": warm_start,
            }
            save_weights(
                path,
                {
                    "format": FORMAT,
                    "case_sha256": case_digest(case),
                    "mac_sha256": mac_hash,
                    "packed_velocity_binding": packed_velocity(mac),
                    "temperature_scale_K": norm[0],
                    "boundary_layer_m": norm[1],
                    "step": steps,
                    "model": model.state_dict(),
                    "training": stats,
                },
            )
    finally:
        torch.set_num_threads(old_threads)
    return stats


@torch.inference_mode()
def predict(case, velocity, path, *, device="cpu"):
    """输出原生网格绝对温度 K 和守恒核验，结果无需参考温度。"""
    operator, mac = _physics(case, velocity)
    state, binding = load_weights(path, case, mac)
    device = _device(device)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(min(old_threads, 4))
    try:
        with torch.random.fork_rng(devices=[]):
            model = _model(operator, device, (state["temperature_scale_K"], state["boundary_layer_m"]))
        model.load_state_dict(state["model"])
        labels = operator.case.regions.ravel()
        rise = np.empty(len(labels))
        fluid = np.flatnonzero(labels == 0)
        distances = _distances(case, operator)
        dtype = model.lower.dtype
        for begin in range(0, len(fluid), 4096):
            ids = fluid[begin : begin + 4096]
            points = torch.as_tensor(operator.centers[ids], dtype=dtype, device=device)
            distance = (
                torch.as_tensor(distances[begin : begin + len(ids)], dtype=dtype, device=device)
                if distances is not None
                else None
            )
            inputs, lift, near = model.fluid_inputs(points, distance)
            values = model.scale * lift * (model.fluid(inputs) + near * model.mean)
            rise[ids] = values.flatten().cpu().double().numpy()
        solid = np.flatnonzero(labels != 0)
        for begin in range(0, len(solid), 4096):
            ids = solid[begin : begin + 4096]
            points = torch.as_tensor(operator.centers[ids], dtype=dtype, device=device)
            regions = torch.as_tensor(labels[ids].astype(np.int64), device=device)
            rise[ids] = model.solid_rise(points, regions).flatten().cpu().double().numpy()
    finally:
        torch.set_num_threads(old_threads)
    if not np.isfinite(rise).all():
        raise FloatingPointError("温度推理产生非有限值")
    temperature = rise.reshape(operator.case.regions.shape) + operator.case.inlet
    diagnostics = {
        "checkpoint_step": int(state["step"]),
        "velocity_binding": binding,
        "case_sha256": state["case_sha256"],
        "velocity_sha256": mac_digest(mac),
        "power": operator.power_audit(rise),
        "temperature_min_K": float(temperature.min()),
        "temperature_max_K": float(temperature.max()),
    }
    return temperature, diagnostics


__all__ = ["train", "predict"]
