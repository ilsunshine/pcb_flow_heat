"""单独训练流场、给定流场下的温度，或依次从物理残差训练两个网络。"""
from time import monotonic
from src.runtime import setup, run_flow, known_velocity, run_heat, write_json


def main():
    a, c, info = setup(training=True)
    t0 = monotonic()

    opts = dict(seed=a.seed, device=a.device, log_every=a.log_every)
    info["seed"] = a.seed
    if a.mode in ("flow", "coupled"):
        from src import flow

        stats = flow.train(
            c, a.output / "flow.pt", steps=a.flow_steps, init=a.initial_weights["flow"], **opts
        )
        stats["initialization"] = info["initialization"]["flow"]
        write_json(a.output / "flow_training.json", stats)
        # 训练终点固定后重载网络进行守恒投影，原样交给热网络。
        mac = run_flow(a, c, a.output, info)
    else:
        mac = known_velocity(a, c, info)
    if a.mode != "flow":
        from src import thermal

        stats = thermal.train(
            c, mac, a.output / (a.mode + ".pt"), steps=a.thermal_steps, init=a.initial_weights[a.mode], **opts
        )
        stats["initialization"] = info["initialization"][a.mode]
        write_json(a.output / "thermal_training.json", stats)
        run_heat(a, c, a.output, mac, info)
    info["elapsed_seconds"] = monotonic() - t0
    write_json(a.output / "summary.json", info)


if __name__ == "__main__":
    main()
