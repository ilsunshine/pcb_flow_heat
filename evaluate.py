"""独立后验评分。只在落盘的预测上读取匹配的参考文件。"""
import argparse
import json
from pathlib import Path
import numpy as np
from src.references import has_bundle, read_reference
from src.caseio import axes, load_case, volumes, solid_mask
from src.runtime import ROOT, MAC, checksum, read_mac, write_json


def norms(pred, truth, volume):
    v = np.asarray(volume, dtype=np.float64)
    if pred.shape != truth.shape or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("参考场与预测场形状不一致或含有非有限数")
    r2 = (pred - truth) ** 2
    t2 = truth**2
    if r2.ndim == v.ndim + 1:
        r2 = r2.sum(axis=-1)
        t2 = t2.sum(axis=-1)
    num, den = (float((v * e).sum()) for e in (r2, t2))
    return dict(
        relative_l2=float(np.sqrt(num / den)) if den > 0 else None,
        rmse=float(np.sqrt(num / v.sum())),
        max_abs=float(np.sqrt(r2.max())),
    )


def temperatures(case, pred, truth):
    r = case["region"]
    if pred.shape != r.shape or truth.shape != r.shape:
        raise ValueError("温度场与区域尺寸不匹配")
    volume = volumes(case)
    inlet = case["inlet_temperature"]

    def score(mask):
        p, t, v = pred[mask], truth[mask], volume[mask]
        return dict(
            cells=len(p),
            absolute=norms(p, t, v),
            rise=norms(p - inlet, t - inlet, v),
            peak_K=float(p.max()),
            reference_peak_K=float(t.max()),
            peak_bias_K=float(p.max() - t.max()),
        )

    return dict(
        fluid=score(r == 0),
        solid=score(solid_mask(case)),
        regions={name: score(r == i) for i, name in enumerate(case["region_names"])},
    )


def flow(case, prediction, reference):
    mask = case["fluid_mask"]
    centers = [(a[1:] + a[:-1]) / 2 for a in axes(case)]
    xyz = np.column_stack([v[i] for v, i in zip(centers, np.where(mask))])
    vol = volumes(case)[mask]
    mac = read_mac(prediction / "velocity.npz", case)
    center_velocity = []
    for i, k in enumerate(MAC):
        center_velocity.append(
            0.5
            * (
                np.take(mac[k], range(mask.shape[i]), axis=i)
                + np.take(mac[k], range(1, mask.shape[i] + 1), axis=i)
            )
        )
    u = np.stack(center_velocity, axis=-1)[mask]
    pressure = np.load(prediction / "pressure.npy", allow_pickle=False)[mask]
    if has_bundle(reference):
        ref = read_reference(reference, case, "centers")
    else:
        with np.load(reference, allow_pickle=False) as saved:
            ref = {
                k: saved[k] for k in ("coords_m", "volume_m3", "velocity_m_s", "pressure_Pa") if k in saved
            }
    x = ref["coords_m"]
    v = ref["volume_m3"].reshape(-1)
    if (
        x.shape != xyz.shape
        or v.shape != vol.shape
        or not np.allclose(x, xyz, rtol=0, atol=1.0e-14)
        or not np.allclose(v, vol, rtol=1.0e-12, atol=0)
    ):
        raise ValueError("参考数据的流体坐标或体积与物理网格不一致")
    result = dict(cells=len(v))
    if "velocity_m_s" in ref:
        result["velocity"] = norms(u, ref["velocity_m_s"], v)
    if "pressure_Pa" in ref:
        result["pressure"] = norms(pressure, ref["pressure_Pa"].reshape(-1), v)
    return result


def evaluate(case, prediction, refdir, *, plot=True):
    summary = json.loads((prediction / "summary.json").read_text(encoding="utf-8"))
    if summary["physical_sha256"] != case["fingerprint"]:
        raise ValueError("求解工况与评分工况不符")
    refdir = Path(refdir)
    bundle = refdir / "case.h5" if refdir.is_dir() else refdir
    if not has_bundle(bundle):
        if not refdir.is_dir():
            raise ValueError("参考路径须为完整 H5 或含独立参考的目录")
        bundle = None
    manifest = refdir / "reference.json"
    if bundle is None and manifest.is_file():
        provenance = json.loads(manifest.read_text(encoding="utf-8"))
        if provenance["physical_sha256"] != case["fingerprint"]:
            raise ValueError("参考场与所选物理数据不匹配")
        for key in ("flow_reference.npz", "temperature.npy"):
            if key in provenance and (refdir / key).exists() and checksum(refdir / key) != provenance[key]:
                raise ValueError(f"{key} 已更改，无法匹配参考清单")
    result = dict(
        case_id=case["case_id"],
        mode=summary["mode"],
        physical_sha256=case["fingerprint"],
        references={},
        missing=[],
    )
    if summary["mode"] != "thermal":
        file = bundle or refdir / "flow_reference.npz"
        if file.is_file():
            if checksum(prediction / "velocity.npz") != summary["velocity_sha256"]:
                raise ValueError("落盘速度与冻结记录不符")
            if (
                "pressure_sha256" in summary
                and checksum(prediction / "pressure.npy") != summary["pressure_sha256"]
            ):
                raise ValueError("落盘压力与冻结记录不符")
            result["flow"] = flow(case, prediction, file)
            result["references"]["flow"] = checksum(file)
        else:
            result["missing"].append("flow")
    if summary["mode"] != "flow":
        file = bundle or refdir / "temperature.npy"
        if file.is_file():
            if checksum(prediction / "temperature.npy") != summary["temperature_sha256"]:
                raise ValueError("落盘温度与冻结记录不符")
            t = np.load(prediction / "temperature.npy", allow_pickle=False)
            ref = read_reference(file, case, "temperature") if bundle else np.load(file, allow_pickle=False)
            result["temperature"] = temperatures(case, t, ref)
            result["references"]["temperature"] = checksum(file)
            if plot:
                from src.plots import plot_errors

                plot_errors(case, t, ref, prediction / "temperature_error_3d.png")
        else:
            result["missing"].append("temperature")
    write_json(prediction / "evaluation.json", result)
    return result


def check_discrete_equation(case, prediction):
    """冻结后对同一神经 MAC 的热算子做线性残差诊断。没有读取外部真值。"""
    from scipy.sparse.linalg import spsolve
    from src.thermal import _physics

    velocity = read_mac(prediction / "velocity.npz", case)
    operator, _ = _physics(case, velocity)
    rise = spsolve(operator.matrix, operator.source)
    predicted = np.load(prediction / "temperature.npy", allow_pickle=False)
    direct = rise.reshape(case["region"].shape) + case["inlet_temperature"]
    report = {
        "role": "same_flow_SG_diagnostic_only",
        "mac_sha256": checksum(prediction / "velocity.npz"),
        "peak_linear_residual_W": float(np.abs(operator.matrix @ rise - operator.source).max()),
        "neural_vs_linear": temperatures(case, predicted, direct),
    }
    write_json(prediction / "same_flow_sg.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "pcb1")
    parser.add_argument("--prediction", type=Path, required=True, help="已完成推理的目录")
    parser.add_argument("--reference", type=Path, help="与预测同网格、同工况的完整 H5 或参考目录，默认优先使用内嵌参考的完整 H5，其次为 H5 所在目录")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--same-flow-check", action="store_true", help="仅耦合。后验线性解检查热网络拟合，较大网格需要较多内存")
    args = parser.parse_args()
    folder = args.data if args.data.is_dir() else args.data.parent
    c = load_case(args.data, require_heat=False)
    reference = args.reference or (args.data if has_bundle(args.data) else folder)
    result = evaluate(c, args.prediction, reference, plot=not args.no_plot)
    print(json.dumps({k: v for k, v in result.items() if k != "temperature"}, ensure_ascii=False))
    if result["missing"]:
        missing = "、".join(result["missing"])
        print(f"缺少 {missing} 参考场，已跳过对应误差计算。可通过 --reference 提供匹配的参考数据。")
    if args.same_flow_check:
        if result["mode"] != "coupled":
            parser.error("--same-flow-check 要求两阶段输出")
        print("same flow SG", check_discrete_equation(c, args.prediction)["peak_linear_residual_W"])
    if "temperature" in result:
        for domain in ("fluid", "solid"):
            print(domain, result["temperature"][domain])


if __name__ == "__main__":
    main()
