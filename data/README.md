# PCB 算例与数据格式

[返回项目首页](../README.md) · [物理输入读取](../src/caseio.py) · [参考数据生成](generate_data.py) · [误差评价](../evaluate.py)

两个示例都能直接运行两阶段推理。每个算例的 `case.h5` 保存物理输入，`parameters.yaml` 描述如何构造该工况。推理只读取 H5 和对应的模型权重，修改 YAML 后需要重新生成 H5 才能改变求解输入。

| 算例 | 物理输入 | 参数 | 器件 | 总发热量 | 入口平均速度 |
| --- | --- | --- | --- | ---: | ---: |
| `pcb1` | [case.h5](pcb1/case.h5) | [parameters.yaml](pcb1/parameters.yaml) | SoC、SRAM、PMIC、Ethernet | 6.800 W | 0.12000 m/s |
| `pcb2` | [case.h5](pcb2/case.h5) | [parameters.yaml](pcb2/parameters.yaml) | D01、D02、D03 | 2.531 W | 0.11737 m/s |

两例的网格均为 80 × 80 × 48，入口温度为 300 K。各自的流体单元数为 299,008 和 298,880。材料分布和流动条件不同，权重按工况绑定，请勿混用。

## 1. 从物理输入到预测场

在项目根目录运行以下命令。`--data` 接受 H5 文件或含 `case.h5` 的目录。`--output` 应指向新目录，重复运行时可省略该选项，程序会自动生成独立目录。

```bash
python inference.py --data data/pcb1 --output results/pcb1/demo
python inference.py --data data/pcb2 --output results/pcb2/demo
```

默认的 `coupled` 模式先用 `weights/<case_id>/flow.pt` 预测速度和压力，再固定守恒面速度，用同目录的 `coupled.pt` 预测温度。这个过程无需安装 OpenFOAM，也无需参考解。

| 输出文件 | 数据和单位 |
| --- | --- |
| `velocity.npz` | 交错网格上的三个面速度分量 `ux`、`uy`、`uz`，单位 m/s，另含 `grid_sha256` 以核对网格和区域标签 |
| `pressure.npy` | 格心表压，单位 Pa。仅流体区有效，固体位置填零 |
| `temperature.npy` | 流体与固体的格心绝对温度，单位 K |
| `flow.json`、`summary.json` | 流场阶段的守恒诊断及整次求解的工况、权重校验值、热平衡和分区峰温 |

**读取固体峰温。** 以下 Python 片段使用上面第一条命令的输出。对随包两例，`region == 0` 表示流体，正编号表示 PCB 和器件。仅对固体取最大值，避免把流体峰温当成器件温度。

```python
import numpy as np
from src.caseio import load_case, solid_mask

case = load_case("data/pcb1")
temperature = np.load("results/pcb1/demo/temperature.npy", allow_pickle=False)
assert temperature.shape == case["region"].shape
print(f"{case['case_id']} 固体峰温 {temperature[solid_mask(case)].max():.2f} K")
```

**面速度的方向与形状。** 设网格单元数为 `(nx, ny, nz)`。压力和温度均为这个形状，速度则存放在各轴的单元面上。三个分量以全局坐标轴正向为正。

| NPZ 键 | 形状 | 两个示例的形状 |
| --- | --- | --- |
| `ux` | `(nx+1, ny, nz)` | `(81, 80, 48)` |
| `uy` | `(nx, ny+1, nz)` | `(80, 81, 48)` |
| `uz` | `(nx, ny, nz+1)` | `(80, 80, 49)` |

单独求温度时，`--mode thermal --velocity <路径>` 可接收上述 NPZ 或含参考面速度的完整 H5。面速度必须满足流固界面无穿透和局部质量守恒，流体单元的离散散度绝对值不得超过 10⁻⁷ s⁻¹。该模式需另训与输入面速度匹配的 `thermal.pt`。两阶段模式自行生成面速度，不能传入 `--velocity`。

## 2. 物理 H5 结构

根属性 `schema_version` 为 `pcb-cht-1`。数据使用 SI 单位，空间维度按 `(x, y, z)` 排列，用 C 顺序展平时 z 最快。设 `R` 为区域总数，包含流体。

| H5 路径 | 形状 | 含义 |
| --- | --- | --- |
| `metadata_json` | UTF-8 标量字符串 | 工况、区域名、物性和边界条件的 JSON 对象 |
| `has_reference_flow` | 布尔标量，可选 | 两个示例均为 `false`，表示未附带参考流场。生成器重建物理输入时可省略此字段 |
| `grid/x_edges`、`grid/y_edges`、`grid/z_edges` | 各轴 `(n+1,)` | 严格递增的单元边界坐标，单位 m，可非均匀 |
| `grid/region` | `(nx, ny, nz)` | 整数区域号，从 0 到 R−1 连续编号 |
| `materials/conductivity` | `(R,)` | 各区域导热率，单位 W/(m·K) |
| `materials/source` | `(R,)` | 各区域体热源密度，单位 W/m³ |
| `flow/inlet_velocity` | `(ny, nz, 3)` | x 最小面上的三分量速度，单位 m/s。固体覆盖处为零 |
| `flow/outlet_pressure` | 标量 | x 最大面上的出口表压，单位 Pa |
| `flow/body_force` | `(nx, ny, nz, 3)` | 体力密度，单位 N/m³。当前模型仅支持全零 |

`metadata_json` 中的 `case_id` 用于选择权重目录。新工况采用独立名称并设置 `profile="generic"`。内置 `pcb1` 和 `pcb2` 仅适用于各自已登记的物理输入。

`region_names` 按区域号排列，名称唯一。将 `materials/source` 按 `grid/region` 取值可得到逐单元热源密度，再乘单元体积并求和即可恢复总发热量。流体区域须连通并贯穿 x 两端。

两阶段求解还需在元数据中提供 `density_kg_m3`、`dynamic_viscosity_Pa_s`、`specific_heat_J_kgK` 和 `inlet_temperature_K`。可用 `board_region_id` 指定板材区域。热边界字段 `thermal_bc` 采用以下设置。

```json
{
  "x_min": "inlet_temperature",
  "x_max": "zero_conductive_flux",
  "transverse": "adiabatic",
  "interfaces": "ideal_contact"
}
```

## 3. 从 YAML 构造新工况

复制 [pcb1](pcb1/parameters.yaml) 或 [pcb2](pcb2/parameters.yaml) 的参数文件作为新工况的起点。更改几何、材料、热源或入口后，请使用新的 `case_id` 并训练对应的模型。

| 字段 | 设置方法 |
| --- | --- |
| `outer_bounds_m` | 风道的两个对角点，按 `[[xmin,ymin,zmin],[xmax,ymax,zmax]]` 排列，单位 m |
| `base_shape`、`subdivision` | 三轴基础格数及每轴统一细分倍数，均为正整数。将示例的细分倍数从 4 改为 1 可恢复 20 × 20 × 12 的粗网格 |
| `geometry` | 每个实体给出唯一的 `name`、与外域格式相同的 `bounds_m` 和导热率 `conductivity_W_m_K` |
| `power_W`、`source_W_m3` | 每个实体至少给一项。优先使用总功率除以体积，否则使用体热源密度。无热源时显式填零 |
| `mean_inlet_velocity_m_s`、`inlet_temperature_K` | 入口截面平均轴向速度和绝对温度 |
| `density_kg_m3`、`dynamic_viscosity_Pa_s` | 空气密度和动力黏度 |
| `specific_heat_J_kgK`、`fluid_conductivity_W_m_K` | 空气比热和导热率 |
| `openfoam.linear_fraction`、`openfoam.max_iterations` | 线性对流格式占比（0 到 1）及 SIMPLE 最大迭代步数。内置 MAC 求解器也使用该占比 |

实体为轴对齐长方体，可以接触，不能重叠或越出外域。风道两端须全开。生成器会在未对齐的实体表面补入网格面，因此最终格数可能增加。若补入的网格面导致同一轴上各格宽度不同，请改用 OpenFOAM 求解流场。

**只生成物理 H5。** 在项目根目录执行下列命令，从 `pcb1` 参数文件重建网络输入，无需先求解参考场。生成新工况时，将 `config` 改为修改后的 YAML 路径。输出文件已存在时需更换路径。

```bash
python -c "from data.generate_data import build_case, save_case; save_case('results/custom/case.h5', build_case(config='data/pcb1/parameters.yaml'))"
python train.py --mode coupled --data results/custom --scratch --output results/custom_train
python inference.py --mode coupled --data results/custom --weights results/custom_train --output results/custom_infer
```

使用原始示例参数重建时，网格、材料、流动输入和求解器计算的物理指纹与随包 H5 一致。生成器还会在 `metadata_json` 中记录细分倍数、区域体积等信息，因此重建文件的字节校验值可能不同。

训练默认执行流场 14,000 步和温度 6,000 步。仅检查流程时，可在训练命令末尾加 `--flow-steps 2 --thermal-steps 2`。短训结果不能用于判断模型精度。

## 4. 可选的参考场与误差评价

**发布包包含物理输入和网络权重，不含独立 CFD 参考场或 OpenFOAM 原生归档。** 重算历史误差需要同一工况、同一网格和对应的参考解。首页的 `pcb1` 基线使用 OpenFOAM 流场，`pcb2` 基线使用交错网格 MAC 有限体积流场。两例的热参考均由冻结流场驱动。更换流场来源可能改变参考峰温和误差。

### 生成完整 H5

[generate_data.py](generate_data.py) 可以脱离神经网络代码单独使用。单独运行时只需脚本、一份配置和 [Python 数值依赖](requirements.txt)。`--case` 选择内置算例，`--config` 指定 YAML 文件，两者互斥。执行以下任一命令可生成参考解。

```bash
# pcb1 需要预先配置 OpenCFD v1906 的 simpleFoam
python data/generate_data.py --case pcb1 --backend openfoam --output results/ref1

# pcb2 使用内置 MAC 求解器，并将计算结果导出为 CSV
python data/generate_data.py --case pcb2 --backend mac --csv --output results/ref2
```

两条命令均采用完整网格，计算耗时较长。只运行模型推理时可以跳过此步骤。生成器先计算流场，再固定面速度求解共轭传热，输出 `case.h5`、`parameters.yaml` 和 `summary.json`。摘要中的 `backend`、`flow_recomputed`、`thermal_recomputed` 可用于核对来源。参考场生成与模型推理分别使用不同的输出目录。

| 选项 | 条件与行为 |
| --- | --- |
| `--backend mac` | 内置交错网格流场求解。每轴至少 3 格，同一轴上各格等宽，几何与网格对齐 |
| `--backend openfoam` | 运行外部 `simpleFoam`，可用 `--simplefoam` 指定执行文件。Python 依赖不安装 OpenFOAM |
| `--prepare-only` | 仅在输出目录生成 OpenFOAM 输入和配置副本，不求解、不生成 H5，不能同时指定 `--csv` |
| `--from-openfoam <目录>` | 导入由本脚本制备并已求解的原生目录，需保留协议、场文件和 `log.simpleFoam` |
| `--backend archive` | 需另备 `data/openfoam_archive/<case_id>/` 下的协议、日志、状态和原生场 |
| `--backend published` | 需另备算例目录中的 `reference.json`、`velocity.npz` 和 `flow_reference.npz` |

默认 `--backend auto` 优先调用 `simpleFoam`，缺失时尝试 `archive`。未安装 OpenFOAM 且没有原生归档时，请在满足均匀网格要求的工况上显式使用 `--backend mac`。

### 评价模型

完成第 1 节的 `pcb1` 推理和上面的 `results/ref1` 参考求解后，可以把两份数据配对评分。

```bash
python evaluate.py --data data/pcb1 --prediction results/pcb1/demo --reference results/ref1/case.h5
```

评分程序在预测目录写入 `evaluation.json`。存在温度参考时还会生成 `temperature_error_3d.png`，图中误差为预测温度减参考温度。可用 `--no-plot` 关闭绘图。缺少相应参考时，`missing` 会列出跳过的项目。

相对 L² 和 RMSE 按控制体体积加权。流速评价先把每个方向相对两面的速度取平均，恢复格心速度，再统计流体区域。温度评价分别统计流体、固体和各材料区域。`absolute` 使用绝对温度，`rise` 使用相对入口温度的温升。

### 完整 H5 的附加字段

完整 H5 在物理输入基础上增加 `boundary` 和 `reference` 两组。`reference` 组属性 `format` 为 `pcb-fvm-1`，`physical_sha256` 对应物理输入指纹。[参考读取器](../src/references.py) 会核对物理指纹、数值单位、数组校验值和有限性。

| 路径 | 内容 |
| --- | --- |
| `boundary/conditions_json` | 0 至 5 依次为 x−、x+、y−、y+、z−、z+ 外边界，6 为流固界面，7 为固固界面 |
| `boundary/` 下的数值数组 | `kind`、`owner`、`neighbor`、`center_m`、`normal`、`area_m2`、`face_ijk` 描述边界和材料界面的位置、方向、面积和邻接单元 |
| `reference/flow/ux`、`uy`、`uz` | 面速度，方向和形状与 `velocity.npz` 一致 |
| `reference/flow/coords_m`、`volume_m3` | 流体格心坐标 `(Nf, 3)` 和体积 `(Nf,)`。Nf 为流体单元数，取 `grid/region == 0` 的 C 顺序 |
| `reference/flow/velocity_m_s`、`pressure_Pa` | 同序的格心速度 `(Nf, 3)` 和表压 `(Nf,)` |
| `reference/temperature` | 全域绝对温度 `(nx, ny, nz)`，单位 K |
| `reference/provenance_json` | 流场来源、求解参数、收敛记录和热平衡等信息 |

也可将 `--reference` 指向独立参考文件目录。流场文件 `flow_reference.npz` 需要上述 `coords_m`、`volume_m3`，再按评价目标提供 `velocity_m_s` 或 `pressure_Pa`。温度文件 `temperature.npy` 与预测温度同形、同单位。可用 `reference.json` 保存 `physical_sha256` 和以参考文件名为键的 SHA-256 值，核对数据来源。

### CSV 导出

`--csv` 会在生成目录的 `csv/flow/` 和 `csv/thermal/` 下各写五张 UTF-8 表。两套表共用从零开始的 `cell_id` 和 `face_id`。面按 x、y、z 三组依次排列，各组内部使用 C 顺序。

| 文件 | 内容 |
| --- | --- |
| `parameters.csv` | 工况、物性、求解器、单位及符号约定 |
| `grid_edges.csv` | 坐标轴、边界索引和坐标 |
| `materials.csv` | 区域名称、相别、热源和材料参数 |
| `cells.csv` | 格心坐标、体积、区域和热功率。流场表另含流体格心速度与压力，温度表另含全域温度 |
| `faces.csv` | 两侧单元及区域、法向、面积、面速度、流量与边界条件。温度表还含导热和显焓输运功率 |

内部面的法向从低坐标指向高坐标，外边界法向朝外且 `neighbor_cell_id=-1`。`axis_velocity_m_s` 对应正轴面速度，可用于恢复 MAC 数组。`normal_velocity_m_s` 按面法向取符号。不适用的空值应保持为空，例如固体单元的流速与压力。

## 5. 自定义 H5 的扩展

两个随包示例均使用显式网格和封闭侧壁。下列扩展用于自定义工况。

**点集建网。** 缺少 `grid/region` 时，[网格模块](../src/mesh.py) 根据下表的 `points/` 数据构建控制体。可额外给出三轴边界坐标来指定网格。元数据还需提供 `outer_bounds_m`、`target_shape`、`outlet_pressure_Pa` 和按区域排列的 `materials`，每项包含导热率 `k` 和体热源密度 `Q` 或总功率 `P`。

| 数据集 | 形状 | 含义 |
| --- | --- | --- |
| `xyz`、`region` | `(N,3)`、`(N,)` | 体内点坐标与区域号 |
| `face_xyz`、`normal`、`area` | `(F,3)`、`(F,3)`、`(F,)` | 界面点坐标、从 owner 指出的单位法向与面积 |
| `owner`、`neighbor` | 各 `(F,)` | 界面两侧的区域号 |
| `inlet_yz`、`inlet_velocity`、`inlet_area` | `(M,2)`、`(M,3)`、`(M,)` | 入口点的 y、z 坐标、三分量速度和面面积 |

**开放截域。** 仅适用于已给出 `grid/region` 的 `generic` 工况。设置 `metadata_json.open_boundary_model` 为 `open_cuts_inflow_at_inlet_temperature_v1` 后，需同时提供以下数据。

- `flow/cut_velocity/y_min` 与 `y_max` 的形状为 `(nx,nz,3)`，`z_min` 与 `z_max` 为 `(nx,ny,3)`。采用全局三分量速度，单位 m/s，固体处为零。
- `flow/outlet_profile` 的形状为 `(ny,nz)`，单位 Pa。流体出口按面积加权的平均表压须与 `flow/outlet_pressure` 一致。
