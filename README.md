# PCB 稳态流动与共轭传热

给定风道、器件布局、材料和边界条件，先求空气流速与压力，再用守恒的面速度求空气、PCB 和器件温度。仓库提供两套独立训练的示例模型 **`pcb1`** 和 **`pcb2`**，安装 Python 依赖即可推理，无需为示例安装 OpenFOAM 或下载额外数据。

[运行示例](#运行示例) · [数据结构](#数据结构) · [仿真结果](#仿真结果) · [训练和评价](#训练和评价) · [数据格式与生成方法](data/README.md)

| 算例 | 发热器件 | 总功率 | 入口平均速度 | 固体峰温预测 | 参考峰温 |
| --- | --- | ---: | ---: | ---: | ---: |
| [pcb1](data/pcb1/parameters.yaml) | SoC、SRAM、PMIC、Ethernet | 6.800 W | 0.12000 m/s | 381.04 K | 397.73 K |
| [pcb2](data/pcb2/parameters.yaml) | D01、D02、D03 | 2.531 W | 0.11737 m/s | 333.61 K | 346.15 K |

两块板的固体峰温分别低估 **16.70 K** 和 **12.54 K**。表中取所有固体单元中心的最高温度，终端的 `T_max` 还包括流体。参考值来自下文的独立数值对照。

## 运行示例

在项目根目录使用 64 位 Python 3.10 环境。依赖版本见 [requirements.txt](requirements.txt)，CPU 可运行两例。需要 GPU 时请使用与本机兼容的 PyTorch 构建。

```bash
python -m pip install -r requirements.txt
python inference.py --data data/pcb1 --output results/pcb1/demo
python inference.py --data data/pcb2 --output results/pcb2/demo
```

去掉 `--output` 可重复运行。程序会在 `results/<case_id>/` 下新建带时间戳的目录，指定已存在的输出目录会报错。直接执行 `python inference.py` 默认运行 `pcb1` 的两阶段模式。使用 `--device cpu` 可固定到 CPU，默认自动选择可用的 CUDA 设备或 CPU。

**查看结果。** 在项目根目录运行以下 Python 片段，读取上面两个示例的器件峰温。各区域温度的单位均为 K。

```python
import json
from pathlib import Path

for board in ("pcb1", "pcb2"):
    folder = Path("results") / board / "demo"
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    peaks = report["peak_K_by_region"]
    print(board, {k: round(v, 2) for k, v in peaks.items() if k != "fluid"})
```

## 两阶段求解

1. **流动。** [流场网络](src/flow/) 求解稳态不可压缩动量方程和连续性方程。两个示例均在 40 × 40 × 24 的交错网格上训练，经通量投影和嵌套细化，将三个方向的守恒面速度传给热求解器。
2. **传热。** [温度网络](src/thermal/) 固定上一步的面速度，在 80 × 80 × 48 网格上求解流体对流扩散与固体导热。入口空气温度为 300 K，器件内部均匀发热。流固界面按理想热接触处理，温度不反馈到动量方程。

适用条件为稳态、恒物性、不可压层流、零体力。两个示例的风道均为 130 × 50 × 84 mm，流动主方向为 +x，板厚方向为 y。模型按工况分别训练，调整布局、功率或边界条件后应重新训练。推理会检查工况、权重与面速度是否匹配。

## 数据结构

| 位置 | 用途 |
| --- | --- |
| [data/pcb1/](data/pcb1/) 和 [data/pcb2/](data/pcb2/) | `parameters.yaml` 记录几何、功率、材料和边界参数，`case.h5` 是求解器直接读取的物理输入 |
| [weights/pcb1/](weights/pcb1/) 和 [weights/pcb2/](weights/pcb2/) | 各含流场权重 `flow.pt` 与对应温度权重 `coupled.pt` |
| [data/generate_data.py](data/generate_data.py) | 从 YAML 构建工况，可选生成有限体积参考场或导出 CSV |
| [src/](src/) | 数据读写、网格、流场和温度求解器、两阶段守恒交接 |
| `results/<case_id>/` | 本地运行时创建，包含预测场和诊断信息 |

H5 按 `(x, y, z)` 排列，`grid/region` 中 0 表示空气，正整数对应 `metadata_json` 中的区域名称。`materials/` 提供导热系数和体热源，`flow/` 提供入口速度、出口压力和体力。**运行时读取 H5，修改 YAML 后须重新生成输入。** 完整字段、单位和自定义工况见[数据说明](data/README.md)。

| 两阶段推理输出 | 内容与形状 |
| --- | --- |
| `velocity.npz` | 面速度（m/s）。`ux` 为 81 × 80 × 48，`uy` 为 80 × 81 × 48，`uz` 为 80 × 80 × 49 |
| `pressure.npy` | 格心静压（Pa），80 × 80 × 48。出口静压为零，仅流体区域有物理意义 |
| `temperature.npy` | 全域格心绝对温度（K），80 × 80 × 48 |
| `flow.json`、`summary.json` | 流量守恒、权重校验值、工况指纹、热平衡和分区峰温 |

## 仿真结果

以下为 2026 年 12 月 14 日两阶段模型的历史基线。先冻结网络输出，再与独立数值解对照。`pcb1` 使用 OpenFOAM 流场，`pcb2` 使用交错网格有限体积法（MAC）流场，两例均使用对应流场驱动的迎风有限体积热解作参考。

| 指标 | pcb1 | pcb2 |
| --- | ---: | ---: |
| 速度相对 L² 误差 | 5.883% | 4.757% |
| 压力相对 L² 误差 | 12.063% | 11.205% |
| 流体 / 固体绝对温度相对 L² 误差 | 1.739% / 2.401% | 0.467% / 1.666% |
| 流体 / 固体温升相对 L² 误差 | 26.572% / 10.437% | 18.624% / 16.364% |
| 流体 / 固体温度 RMSE | 5.380 / 9.355 K | 1.418 / 5.556 K |
| 固体峰温偏差（预测 − 参考） | −16.70 K | −12.54 K |

相对误差和 RMSE 按控制体体积加权。温升以入口温度 300 K 为基准。同样的温度偏差，除以绝对温度范数会得到更小的相对误差。评估器件散热时，应同时查看温升和局部峰温。

- **pcb1** 的参考热点位于 SoC。模型预测的固体峰温为 381.04 K，全域峰温为 389.44 K。流体最低温度约 280.98 K，低于入口温度，表明该工况存在局部非物理下冲。
- **pcb2** 的参考热点位于 D03。模型预测的固体峰温为 333.61 K，MAC 流场对应的参考峰温为 346.15 K。

## 训练和评价

默认训练会按阶段加载现有权重。以下命令用 `--scratch` 从头训练，再用新权重推理。默认流场 14,000 步、温度 6,000 步、随机种子 42。短流程检查可将两阶段步数各改为 2，短训结果只用于验证接口。

```bash
python train.py --data data/pcb1 --scratch --output results/pcb1/fit
python inference.py --data data/pcb1 --weights results/pcb1/fit --output results/pcb1/replay
```

三个入口分别为 [train.py](train.py)、[inference.py](inference.py) 和 [evaluate.py](evaluate.py)。`--mode coupled` 默认按顺序求解，`--mode flow` 只求流动。`--mode thermal` 是单独的温度对照，需要给定面速度并另行训练 `thermal.pt`，随包的 `coupled.pt` 用于两阶段模式。

**重算误差需要参考场。** 两个示例的 H5 均只含物理输入。按[数据生成说明](data/README.md#生成完整-h5)生成同一工况、同一网格的完整参考 H5 后，可运行以下命令。

```bash
python evaluate.py --data data/pcb1 --prediction results/pcb1/demo --reference results/ref1/case.h5
```

评分会写出 `evaluation.json`。有温度参考时还会生成 `temperature_error_3d.png`。缺少参考场的项目列在 `missing` 中。使用 `--same-flow-check` 可检查冻结流速下的热离散方程，该诊断只反映同一流场上的数值偏差。
