"""独立训练/推理的共享参数、物理输入和文件输出。"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import stat
import sys
import numpy as np
import torch
from .caseio import load_case
from .references import has_bundle, read_reference

ROOT = Path(__file__).resolve().parents[1]
MAC = ("ux", "uy", "uz")


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    def plain(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(str(type(v)))

    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=plain) + "\n", encoding="utf-8"
    )


def _training_initialization(args, default_directory, stages, parser):
    """逐阶段选择热启动检查点，只允许缺失文件时改用随机初始化。"""
    if args.scratch and args.weights is not None:
        parser.error("--scratch 与 --weights 不能同时使用")
    if args.scratch:
        directory, source = None, "scratch"
    elif args.weights is None:
        directory, source = default_directory, "default"
    else:
        directory, source = args.weights, "explicit"
        if not directory.is_dir():
            parser.error(f"--weights 需要有效的权重目录：{directory}")

    paths, records = {}, {}
    for stage in stages:
        path = None
        candidate = directory / f"{stage}.pt" if directory is not None else None
        if candidate is None:
            print(f"[训练初始化] {stage}：按 --scratch 随机初始化", flush=True)
        else:
            try:
                mode = candidate.stat().st_mode
            except FileNotFoundError:
                print(f"警告 [训练初始化] {stage}：缺少 {candidate}，使用随机初始化", file=sys.stderr, flush=True)
            except OSError as error:
                parser.error(f"无法访问 {stage} 权重 {candidate}：{error}")
            else:
                if not stat.S_ISREG(mode):
                    parser.error(f"{stage} 权重应为普通文件：{candidate}")
                path = candidate
                print(f"[训练初始化] {stage}：加载初始权重 {path}", flush=True)
        paths[stage] = path
        records[stage] = {
            "strategy": "checkpoint" if path is not None else "random",
            "source": source,
            "candidate": str(candidate) if candidate is not None else None,
            "checkpoint_sha256": checksum(path) if path is not None else None,
        }
    return paths, records


def setup(training):
    p = argparse.ArgumentParser(description="训练 PCB 流热网络" if training else "使用 PCB 网络独立推理")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "pcb1", help="物理 H5 或含 case.h5 的目录")
    p.add_argument("--mode", choices=("flow", "thermal", "coupled"), default="coupled")
    weights_help = "初始权重目录，默认 weights/<case_id>，各阶段缺少对应 .pt 时随机初始化" if training else "权重目录，须包含所选模式所需的 .pt 文件"
    p.add_argument("--weights", type=Path, help=weights_help)
    p.add_argument(
        "--velocity", type=Path, help="仅 thermal，指定 MAC 的 NPZ 或完整参考 H5。默认先找内嵌面速度，再找同目录 velocity.npz"
    )
    p.add_argument("--device", default="auto", help="auto、cpu 或 cuda:0")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, help="新输出目录。缺省时自动按时间命名")
    if training:
        p.add_argument("--scratch", action="store_true", help="所有阶段强制随机初始化，与 --weights 互斥")
        p.add_argument("--flow-steps", type=int, default=14000)
        p.add_argument("--thermal-steps", type=int, default=6000)
        p.add_argument("--log-every", type=int, default=200)
        p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.threads < 1:
        p.error("--threads 必须为正")
    torch.set_num_threads(a.threads)
    if a.device == "auto":
        a.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if a.data.is_dir():
        a.data = a.data / "case.h5"
    case = load_case(a.data, require_heat=a.mode != "flow")
    case_id = case["case_id"]
    package = ROOT / "weights" / case_id
    if a.mode == "thermal":
        a.velocity = a.velocity or (a.data if has_bundle(a.data) else a.data.with_name("velocity.npz"))
        if not a.velocity.is_file():
            p.error("单独温度场需要完整参考 H5、--velocity 或同目录的 velocity.npz")
    elif a.velocity:
        p.error("只有 thermal 模式可以指定 --velocity。两阶段模式自动使用神经流场。")
    stages = ("flow", "coupled") if a.mode == "coupled" else (a.mode,)
    if training:
        a.initial_weights, initialization = _training_initialization(a, package, stages, p)
    else:
        a.weights = a.weights or package
        for stage in stages:
            weight = a.weights / f"{stage}.pt"
            if not weight.is_file():
                p.error(f"缺少 {weight}。新算例先训练，再用 --weights 指定其输出目录")
    name = (
        ("train" if training else "infer") + "_" + a.mode + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    a.output = a.output or ROOT / "results" / case_id / name
    a.output.mkdir(parents=True, exist_ok=False)
    info = dict(
        case_id=case_id,
        mode=a.mode,
        physical_sha256=case["fingerprint"],
        profile=case["profile"],
        grid=list(case["region"].shape),
        device=a.device,
        threads=a.threads,
        hardware=torch.cuda.get_device_name(torch.device(a.device))
        if a.device.startswith("cuda")
        else platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        internal_reference_read=False,
    )
    print(f"{case_id} / {a.mode} / {a.device} / {a.output}", flush=True)
    info["boundary_source"] = "prescribed"
    if training:
        info["initialization"] = initialization
        info["warm_start"] = any(path is not None for path in a.initial_weights.values())
    return a, case, info


def grid_digest(case):
    h = hashlib.sha256()
    for key in ("x_edges", "y_edges", "z_edges", "region"):
        h.update(np.asarray(case[key], dtype="<i8" if key == "region" else "<f8").tobytes())
    return h.hexdigest()


def read_mac(path, case):
    with np.load(path, allow_pickle=False) as f:
        if "grid_sha256" in f and str(f["grid_sha256"]) != grid_digest(case):
            raise ValueError("面速度与当前非均匀网格、材料标签不匹配")
        mac = {k: np.asarray(f[k], float) for k in MAC}
    for i, k in enumerate(MAC):
        expected = list(case["region"].shape)
        expected[i] += 1
        if mac[k].shape != tuple(expected) or not np.isfinite(mac[k]).all():
            raise ValueError(f"{path.name} 中 {k} 需要形状 {tuple(expected)} 的有限面速度")
    return mac


def run_flow(a, c, weights, info):
    from . import flow

    fields, diag = flow.predict(c, weights / "flow.pt", device=a.device)
    mac = {k: fields[k] for k in MAC}
    np.savez_compressed(a.output / "velocity.npz", grid_sha256=grid_digest(c), **mac)
    np.save(a.output / "pressure.npy", fields["pressure"])
    info["pressure_sha256"] = checksum(a.output / "pressure.npy")
    info["flow"] = diag
    info["flow_weight_sha256"] = checksum(weights / "flow.pt")
    info["velocity_sha256"] = checksum(a.output / "velocity.npz")
    info["velocity_source"] = "neural_mac"
    write_json(a.output / "flow.json", info)
    print(f"MAC: div_max={diag['divergence_max_s_inv']:.4g} 1/s", flush=True)
    return mac


def known_velocity(a, c, info):
    info["velocity_source"] = "provided_mac"
    info["velocity_sha256"] = checksum(a.velocity)
    if has_bundle(a.velocity):
        info.update(
            velocity_grid_binding="physical_sha256",
            prescribed_reference_flow="H5 reference/flow",
            internal_reference_read=True,
            reference_use="thermal transport input only, no temperature targets",
        )
        return read_reference(a.velocity, c, "mac")
    manifest = a.velocity.with_name("reference.json")
    if manifest.exists() and a.velocity.name == "velocity.npz":
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            record.get("grid_sha256") != grid_digest(c)
            or record.get("velocity.npz") != info["velocity_sha256"]
        ):
            raise ValueError("已知流场与登记的非均匀网格或文件摘要不符")
        info["velocity_grid_binding"] = "manifest"
        info["prescribed_reference_flow"] = record.get("flow", "registered MAC")
        info["internal_reference_read"] = True
        info["reference_use"] = "thermal transport input only, no training labels or temperature targets"
    else:
        with np.load(a.velocity, allow_pickle=False) as saved:
            info["velocity_grid_binding"] = (
                "stored_digest" if "grid_sha256" in saved else "shape_and_flux_only"
            )
    return read_mac(a.velocity, c)


def run_heat(a, c, weights, mac, info):
    from . import thermal

    path = weights / (a.mode + ".pt")
    temp, diag = thermal.predict(c, mac, path, device=a.device)
    if not np.isfinite(temp).all():
        raise FloatingPointError("温度预测非有限")
    np.save(a.output / "temperature.npy", temp)
    info["temperature_sha256"] = checksum(a.output / "temperature.npy")
    info["thermal_weight_sha256"] = checksum(path)
    info["thermal"] = diag
    info["peak_K_by_region"] = {
        name: float(temp[c["region"] == i].max()) for i, name in enumerate(c["region_names"])
    }
    print(f"T_max={temp.max():.4f} K", flush=True)
