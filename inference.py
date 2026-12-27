"""仅推理，结果落盘后可用 evaluate.py 单独评分。"""
from time import monotonic
from src.runtime import setup, run_flow, known_velocity, run_heat, write_json


def main():
    a, c, info = setup(training=False)
    t0 = monotonic()
    mac = known_velocity(a, c, info) if a.mode == "thermal" else run_flow(a, c, a.weights, info)
    if a.mode != "flow":
        run_heat(a, c, a.weights, mac, info)
    info["elapsed_seconds"] = monotonic() - t0
    write_json(a.output / "summary.json", info)


if __name__ == "__main__":
    main()
