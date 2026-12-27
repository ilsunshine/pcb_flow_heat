"""稳态不可压缩神经 MAC 流场的训练与推理入口。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..caseio import digest
from .network import BalanceLoss, MultiScaleResidual, NeuralState
from .nonuniform import NonuniformGrid, NonuniformMACPhysics

__all__ = ["train", "predict"]

_WIDTH, _DEPTH, _CHANNELS = 48, 3, 6
_CENTRAL, _LR, _VISCOSITY_START = 0.9, 0.0015, 4.0


def _case_arrays(case):
    """取出 SI 坐标、区域和面格心边界值，核对流动格式。"""
    axes = tuple(np.asarray(case[f"{axis}_edges"], dtype=float) for axis in "xyz")
    region = np.asarray(case["region"])
    inlet = np.asarray(case["inlet_velocity"], dtype=float)
    if not np.array_equal(case["fluid_mask"], region == 0):
        raise ValueError("fluid_mask 与区域 0 的流体标签不一致")
    body_force = np.asarray(case["body_force"])
    if body_force.shape != (*region.shape, 3) or np.any(body_force != 0.0):
        raise ValueError("当前稳态神经 MAC 要求格心体力为零")
    return axes, region, inlet


def _model(case, device, *, training=True):
    """为同一物理输入创建实际网格与训练时的坐标网络。"""
    axes, region, inlet = _case_arrays(case)
    density = float(case["density"])
    viscosity = float(case["dynamic_viscosity"])
    outlet = float(case["outlet_pressure"])
    if not np.isfinite([density, viscosity, outlet]).all() or min(density, viscosity) <= 0.0:
        raise ValueError("密度和黏度须为正，出口压力须为有限值")
    profile = case["profile"]
    if profile in {"pcb1", "pcb2"}:
        from .legacy import make_physics

        op, geometry = make_physics(case, axes, region, inlet, device)
        objective = MultiScaleResidual
    elif profile == "generic":
        grid = NonuniformGrid(
            axes, region, _CENTRAL, inlet_velocity=inlet, viscosity=viscosity / density,
            cut_velocity=case.get("cut_velocity"),
            outlet_offset=(case["outlet_profile"] - outlet) / density if "outlet_profile" in case else None,
        )
        op = NonuniformMACPhysics(grid, device, density=density, outlet_pressure=outlet)
        geometry = None
        objective = BalanceLoss
    else:
        raise ValueError(f"未知的流场配置 {profile!r}")
    return NeuralState(op, geometry, _WIDTH, _DEPTH, _CHANNELS), objective(op) if training else None


@torch.no_grad()
def _measure(op, u, p):
    """用真实黏度记录训练点物理量，保留动量、连续性和通流指标。"""
    r, d = op.equation(u, p)
    momentum = (r.square() * op.volume).mean()
    mass = (d.square() * getattr(op, "mass_weight", 1.0)).mean()
    if hasattr(op, "section_flux"):
        flux = op.section_flux(u)
    else:
        axial = op.faces(u)[: op.offsets[1]].view(op.grid.shapes[0])
        flux = axial.sum(dim=(1, 2)) * float(np.prod(op.grid.spacing[1:]))
    score = momentum * (op.scale_x / op.scale_p) ** 2 + 2.0 * mass * (op.scale_x / op.scale_u) ** 2
    return {
        "physics_score": float(score),
        "momentum_rms_m_s2": float(momentum.sqrt()),
        "continuity_rms_s_inv": float(mass.sqrt()),
        "inlet_flow_m3_s": float(flux[0]),
        "section_flux_relative_max": float(
            ((flux - op.flux_targets) / flux[0]).abs().max() if hasattr(op, "flux_targets")
            else (flux / flux[0] - 1.0).abs().max()
        ),
    }


def _load_state(model, case, path, *, exact_physics):
    """加载训练权重，推理时核对其物理指纹或原始封存配置。"""
    saved = torch.load(path, weights_only=True, map_location=model.op.device)
    config = saved["config"]
    if "physical_sha256" in config:
        if config["profile"] != case["profile"]:
            raise ValueError("流场权重与算例配置不同")
        if exact_physics and config["physical_sha256"] != digest(case):
            raise ValueError("流场权重与输入工况的物理指纹不一致")
    else:
        from .legacy import verify_archive

        verify_archive(case, config)
    model.load_state_dict(saved["state"], strict=True)
    return saved


def train(case, path, *, steps=14000, device="cpu", init=None, seed=42, log_every=200):
    """只使用物理输入训练，保存终点网络及训练配置。"""
    if min(steps, log_every) <= 0:
        raise ValueError("训练步数与记录间隔须为正")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    start = monotonic()
    torch.manual_seed(seed)
    model, loss = _model(case, torch.device(device))
    if init is not None:
        _load_state(model, case, Path(init), exact_physics=False)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=_LR, weight_decay=5.0e-7, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.06 * _LR)
    transition = max(1, int(0.42 * steps))
    config = {
        "physical_sha256": digest(case),
        "case_id": str(case["case_id"]),
        "profile": case["profile"],
        "grid": model.op.grid.cells.tolist(),
        "seed": seed,
        "steps": steps,
        "width": _WIDTH,
        "depth": _DEPTH,
        "lattice_channels": _CHANNELS,
        "lr": _LR,
        "viscosity_start_multiplier": _VISCOSITY_START,
        "central_fraction": _CENTRAL,
        "multiscale_pool_sizes": [2, 4],
        "continuity_weight": 2.0,
        "init": str(init) if init is not None else None,
        "reference_read": False,
    }
    with torch.no_grad():
        history = [{"step": 0, **_measure(model.op, *model())}]
    for step in range(1, steps + 1):
        viscosity = _VISCOSITY_START ** max(0.0, 1.0 - step / transition)
        momentum, continuity = loss(*model.op.equation(*model(), viscosity_factor=viscosity))
        optimizer.zero_grad(set_to_none=True)
        (momentum + 2.0 * continuity).backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % log_every == 0 or step == steps:
            with torch.no_grad():
                row = {
                    "step": step,
                    "elapsed_seconds": monotonic() - start,
                    "viscosity_multiplier": viscosity,
                    **_measure(model.op, *model()),
                }
            if not math.isfinite(row["physics_score"]):
                raise RuntimeError(f"第 {step} 步产生非有限流场残差")
            history.append(row)
            print(json.dumps({"stage": "flow", **row}), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state": model.state_dict(), "step": steps, "config": config}, temp)
    temp.replace(path)
    return {"configuration": config, "history": history, "elapsed_seconds": monotonic() - start}


def predict(case, path, *, device="cpu"):
    """载入神经权重并返回保守面速度与格心静压。"""
    from .handoff import export

    started = monotonic()
    with torch.no_grad():
        model, _ = _model(case, torch.device(device), training=False)
        saved = _load_state(model, case, Path(path), exact_physics=True)
        u, p = model.eval()()
        velocity, pressure = u.double().cpu().numpy(), p.double().cpu().numpy()
        metrics = _measure(model.op, u, p)
    fields, diagnostics = export(case, model.op.grid, velocity, pressure)
    diagnostics.update(
        {
            "reference_read": False,
            "step": int(saved["step"]),
            "raw_neural_metrics": metrics,
            "elapsed_seconds": monotonic() - started,
        }
    )
    return fields, diagnostics
