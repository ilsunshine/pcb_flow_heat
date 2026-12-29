# PCB 稳态流动与共轭传热

本项目用神经网络和有限体积法求解 PCB 风冷问题。先求空气速度与压力，再固定满足质量守恒的面速度，求空气、PCB 和器件的温度。仓库提供两套独立训练的示例模型 **`pcb1`** 和 **`pcb2`**，安装 Python 依赖即可推理，无需为示例安装 OpenFOAM 或下载额外数据。

[运行示例](#运行示例) · [仿真结果](#仿真结果) · [温度误差对比图](#温度误差对比图) · [PDE 模型与假设](#pde-模型与假设) · [两阶段求解](#两阶段求解) · [数据结构](#数据结构) · [训练和评价](#训练和评价) · [数据生成](data/README.md)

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

在项目根目录运行以下 Python 片段，读取两块 PCB 和各器件的峰温。各区域温度的单位均为 K。

```python
import json
from pathlib import Path

for board in ("pcb1", "pcb2"):
    folder = Path("results") / board / "demo"
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    peaks = report["peak_K_by_region"]
    print(board, {k: round(v, 2) for k, v in peaks.items() if k != "fluid"})
```

## 仿真结果

以下为 2026 年 12 月 14 日记录的两阶段仿真结果。网络输出冻结后，与独立数值解对照。`pcb1` 使用 OpenFOAM 流场，`pcb2` 使用交错网格有限体积法（MAC）流场，两例均在对应的参考流场上用迎风有限体积法计算参考温度。下表衡量两个阶段合在一起的误差，其中也包含流场和热离散格式的差异。

| 指标 | pcb1 | pcb2 |
| --- | ---: | ---: |
| 速度相对 L² 误差 | 5.883% | 4.757% |
| 压力相对 L² 误差 | 12.063% | 11.205% |
| 流体 / 固体绝对温度相对 L² 误差 | 1.739% / 2.401% | 0.467% / 1.666% |
| 流体 / 固体温升相对 L² 误差 | 26.572% / 10.437% | 18.624% / 16.364% |
| 流体 / 固体温度 RMSE | 5.380 / 9.355 K | 1.418 / 5.556 K |
| 固体峰温偏差（预测 − 参考） | −16.70 K | −12.54 K |

相对误差和 RMSE 按控制体体积加权。温升以入口温度 300 K 为基准。同样的温度偏差，除以绝对温度范数会得到更小的相对误差。评估器件散热时，应同时查看温升和局部峰温。

## 温度误差对比图

图中每个点代表一个单元中心。左图为空气，右图为 PCB 和器件。误差定义为 $T_{\mathrm{pred}}-T_{\mathrm{ref}}$，**蓝色表示预测偏冷，红色表示预测偏热**。各面板使用独立的对称反双曲正弦色标，比较幅值时请读色条上的 K 值。

每例展示 15,000 个空气单元并保留误差极值，固体单元全部展示。RMSE 和最大绝对误差都按各自区域的全部单元计算。逐点最大绝对误差和两个温度场各自峰值的差是不同的指标。

### pcb1 · 四器件布局

![pcb1 空气与固体的三维温度误差，固体整体偏冷，最大绝对误差 17.1 K](report/figures/pcb1_temperature_error.png)

参考热点位于 SoC。固体区域普遍偏冷，固体峰温低估 **16.70 K**。模型预测的固体峰温为 381.04 K，含空气的全域峰温为 389.44 K。流体最低温度约 280.98 K，低于 300 K 的入口温度，存在局部非物理下冲。

### pcb2 · 三器件布局

![pcb2 空气与固体的三维温度误差，板上同时存在偏冷和偏热区域，固体最大绝对误差 14.1 K](report/figures/pcb2_temperature_error.png)

参考热点位于 D03。板上同时存在偏冷和偏热区域。模型预测的固体峰温为 333.61 K，相比 MAC 流场驱动的参考峰温 346.15 K 低 **12.54 K**。图表中的偏差按未舍入的原始温度计算。

## PDE 模型与假设

`pcb1` 和 `pcb2` 都在 130 × 50 × 84 mm 的风道中求解。空气沿 $+x$ 方向流动，$y$ 为板厚方向。模型求稳态解，无需时间初值。每个算例单独训练，改变布局、热源或边界条件后应重新生成输入并训练相应权重。

| 模型假设 | 在这两个算例中的含义 |
| --- | --- |
| 不可压缩层流 | 空气为牛顿流体，密度 1.2 kg/m³，动力黏度 1.8 × 10⁻⁵ Pa·s，无体力、浮力和湍流模型 |
| 恒物性与单向耦合 | 空气比热容 1000 J/(kg·K)，导热率 0.026 W/(m·K)。温度不改变流体物性或速度，忽略黏性耗散和辐射 |
| 分区导热 | 各固体区使用各自的常数标量导热率。器件功率均匀分布在其体积内，PCB 基板自身不发热。接触面无附加热阻 |

### 空气流动

在空气域 $\Omega_f$ 内，速度 $\mathbf u$ 和表压 $p$ 满足稳态不可压缩 Navier–Stokes 方程。$\rho$ 是密度，$\mu$ 是动力黏度。

```math
\nabla\cdot\mathbf u=0,\qquad
\rho\,\nabla\cdot(\mathbf u\otimes\mathbf u)
=-\nabla p+\mu\nabla^2\mathbf u .
```

### 流固共轭传热

以入口温度为基准，令 $\theta=T-T_{\mathrm{in}}$，其中 $T_{\mathrm{in}}=300\,\mathrm K$。空气通过对流和导热传递热量，固体通过导热传递热量。器件 $j$ 的体热源为 $q_j=P_j/V_j$（W/m³）。

```math
\begin{aligned}
\nabla\cdot(\rho c_p\mathbf u\,\theta_f-k_f\nabla\theta_f)&=0
&&\text{in }\Omega_f,\\
-\nabla\cdot(k_j\nabla\theta_j)&=q_j
&&\text{in }\Omega_j .
\end{aligned}
```

### 边界与界面

| 位置 | 流动条件 | 热条件 |
| --- | --- | --- |
| 入口 $x_{\min}$ | 给定轴向双抛物线剖面的面平均值，横向速度为零 | $T=300\,\mathrm K$ |
| 出口 $x_{\max}$ | 表压为零，速度法向梯度为零 | 法向导热通量为零，保留对流排热 |
| 风道四个侧壁 | 静止、无滑移、无穿透 | 绝热 |
| 空气与固体交界面 | 静止、无滑移、无穿透 | 温度连续，法向导热通量连续 |
| 板与器件接触面 | 固体内不求解流动方程 | 温度连续，法向导热通量连续 |

入口横截面坐标归一化为 $\eta,\zeta\in[0,1]$ 后，轴向速度为 $36U\eta(1-\eta)\zeta(1-\zeta)$，$U$ 为表中的截面平均速度。对接触面两侧 $a,b$ 使用同一法向 $\mathbf n$，理想热接触条件为

```math
T_a=T_b,\qquad
-k_a\nabla T_a\cdot\mathbf n=-k_b\nabla T_b\cdot\mathbf n .
```

## 两阶段求解

两个阶段都用神经网络表示未知场，在有限体积网格上计算守恒残差，通过反向传播更新网络参数。从头训练只需要物理输入，推理还需加载两阶段权重。独立数值参考场仅用于评价。以下网格和损失对应随包的两套算例。

| 阶段 | 计算网格 | 网络或数值操作 | 输出 |
| --- | --- | --- | --- |
| 1 · 流场 | 40 × 40 × 24 | 共享坐标网络，交错网格上的动量和连续性残差 | 面法向速度、格心运动学压力 |
| 守恒交接 | 每轴细分 2 倍 | 通量投影、守恒重建、出口修正 | 冻结的三组面速度，另存格心表压 |
| 2 · 温度场 | 80 × 80 × 48 | 流体网络与共享固体网络，统一的能量守恒算子 | 空气、PCB 和器件的格心温度 |

### 流场网络与损失

[流场网络](src/flow/network.py) 在 MAC 交错网格上对自由速度面和流体格心使用同一个多层感知机。输入包含归一化坐标、两组正余弦特征、各实体包围盒的邻近度，以及三层可学习特征网格的三线性插值。三层网格分别为 10 × 10 × 6、20 × 20 × 12 和 41 × 41 × 25，每层 6 个通道。这样网络能同时表示风道尺度的变化和器件附近的局部流动。

- **输出与约束**　3 个宽度为 48 的 SiLU 隐藏层连接 4 个线性输出。每个面只取对应的速度分量，格心只取运动学压力 $\pi=p/\rho$。速度在入口剖面构造的基准场上叠加修正，并逐截面扣除净流量增量。压力修正向出口衰减至零。
- **离散与训练**　[动量算子](src/flow/legacy.py) 的对流通量采用 90% 中心与 10% 迎风的混合格式。两个算例都使用这一比例。`pcb2` 参数文件中的 `linear_fraction: 0.95` 用于生成参考流场。为减弱训练初期对流项的影响，前 5,880 步（默认总步数的 42%）将黏度倍率 $\alpha$ 从约 4 按指数降至 1，之后按真实黏度优化。

令 $L$ 为风道长度，$\nu=\mu/\rho$。用 $C_h$、$G_h$ 和 $D_h$ 分别表示离散对流、梯度和散度算子。归一化的动量残差 $r$ 与连续性残差 $d$ 为

```math
r=\frac{L}{U^2}\left[C_h(\mathbf u)-\alpha\nu\Delta_h\mathbf u+G_h\pi\right],
\qquad d=\frac{L}{U}D_h\mathbf u .
```

除了控制逐点残差，还对局部区域的平均残差施加惩罚，减少整块区域内方向一致的偏差。将网格按每轴 $s=2,4$ 个单元分块，动量额外按速度分量分组。记 $\bar v_g$ 为组内残差均值，$\langle\cdot\rangle$ 为算术平均。

```math
\begin{aligned}
M(v)&=\sum_{s\in\{2,4\}}\frac{s^2}{8}
\left\langle(\bar v_g)^2\right\rangle_{g\in\mathcal G_s},\\
\mathcal L_{\mathrm{flow}}&=\langle w r^2\rangle+M(r)
+2\left[\langle d^2\rangle+M(d)\right].
\end{aligned}
```

出口速度控制体只有半格，权重 $w=0.5$，其余为 1。[训练入口](src/flow/__init__.py) 默认使用 AdamW 和 AMSGrad，学习率按余弦从 0.0015 降至 0.00009。日志中的 `physics_score` 按真实黏度计算，只含逐点项。

### 守恒交接

截面流量正确仍可能伴随局部质量不平衡。[通量投影](src/flow/handoff.py) 固定入口和壁面通量，调整内部面与出口通量，使各单元净流量为零，必要时对回流的出口面重新施加约束。随后[嵌套细化](src/flow/prolong.py)将每个父面分成四个子面，保持总通量，并修正父格内部的新面，使八个子格继承父格散度。

传给温度网络前，程序检查流体单元的最大绝对散度不超过 $10^{-7}\,\mathrm{s}^{-1}$。温度阶段固定使用这些面速度，不向流场网络回传梯度。输出的 `pressure.npy` 来自单独细化的网络压力，已换算为 Pa。

### 温度网络与损失

[温度网络](src/thermal/_network.py) 分成两支，每支有 4 个宽度为 48 的 SiLU 隐藏层和一个线性输出。流体和固体使用不同的位置特征，以表示近壁温度梯度和不同材料内的温升。

| 分支 | 输入特征 | 温升构造 |
| --- | --- | --- |
| 空气 | 全局坐标、三频 Fourier 编码、到最近实体和 PCB 的距离特征、近壁指数项，共 24 维 | 入口乘子强制温升为零，近壁项与固体共享可学习的平均温升参数 |
| PCB 和全部器件 | 实体局部坐标及其三频 Fourier 编码、全局坐标、导热率比、热源强度与三轴尺寸特征，共 29 维 | 所有实体共享一个网络，通过材料与几何特征区分各区域 |

设 $S$ 为温升尺度，$\ell$ 为热边界层长度尺度，$d_w$ 为流体格心到最近实体的距离，$m$ 为共享标量。两支网络的标量输出 $N_f,N_s$ 转换为温升后，统一加上入口温度得到绝对温度。

```math
\theta_f=S\left(1-e^{-(x-x_{\min})/\ell}\right)
\left(N_f+m e^{-d_w/\ell}\right),\qquad
\theta_s=S(N_s+m).
```

[温度训练入口](src/thermal/__init__.py) 根据排出热容流率、风道体积、湿壁面积和发热功率确定 $\ell$ 与 $S$。面速度通过[有限体积能量算子](src/thermal/_operator.py)进入训练。流体内部采用 Scharfetter–Gummel（SG）指数拟合处理对流与扩散，材料界面按两侧半格热阻串联计算导热。每个公共面的热流在相邻两个单元中大小相等、符号相反。

把两支温升合并成向量 $\theta$。令 $A$ 为上述离散算子，$b_i=q_iV_i$，单元净功率残差为 $r_T=A\theta-b$（W）。损失函数同时约束局部温升、各材料区域的热收支和空气沿流向的排热过程。

```math
\mathcal L_T=\mathcal L_{\mathrm{corr}}
+0.1\,\mathcal L_{\mathrm{cell}}
+0.015\,\mathcal L_{\mathrm{region}}
+0.015\,\mathcal L_{\mathrm{segment}} .
```

| 损失项 | 计算方法与作用 |
| --- | --- |
| 校正温升 $\mathcal L_{\mathrm{corr}}$ | 把功率残差转换为温度校正量 $z$，分别计算流体和固体中 $(z/S)^2$ 的体积加权平均，再各取一半，避免流体体积过大掩盖固体误差 |
| 局部单元 $\mathcal L_{\mathrm{cell}}$ | 全域按体积加权平均 $(r_{T,i}/(A_{ii}S))^2$，约束每个控制体的能量平衡 |
| 区域功率 $\mathcal L_{\mathrm{region}}$ | 按空气、PCB 和各器件分别累加净功率残差，归一化后计算加权均方，减少不同器件误差相互抵消 |
| 流向分段 $\mathcal L_{\mathrm{segment}}$ | 沿 $x$ 等分四段，只对各段流体累加残差 $R_s$，计算 $(4R_s/Q)^2$ 的四段平均，$Q$ 为总发热功率 |

<details>
<summary>温度校正与区域功率权重的计算细节</summary>

令 $D=\operatorname{diag}(A)$。分组矩阵 $P$ 依据空间块、材料区域和流体近壁层构造。先进行一次阻尼 Jacobi 松弛，再校正粗网格残差，最后再松弛一次。

```math
\begin{aligned}
z_0 &= 0.7D^{-1}r_T,\\
z_1 &= z_0 + P(P^\top A P)^{-1}P^\top(r_T-Az_0),\\
z &= z_1+0.7D^{-1}(r_T-Az_1).
\end{aligned}
```

校正量只参与训练损失。推理时直接使用两支网络预测的温升。

区域 $j$ 的净功率残差为 $R_j=\sum_{i\in j}r_{T,i}$，热源功率为 $Q_j=\left|\sum_{i\in j}b_i\right|$。若 $Q_j>0.01Q$，取归一化功率 $B_j=Q_j$ 和权重 $w_j=Q_j/Q$。其余区域取 $B_j=Q$ 和 $w_j=0.15$。

```math
\mathcal L_{\mathrm{region}}=
\frac{\sum_j w_j(R_j/B_j)^2}{\sum_j w_j}.
```

</details>

温度阶段采用 Adam，固定学习率 0.002，默认训练 6,000 步。模型未对温度做下限截断，评价时还需检查最低温度是否符合物理条件。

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

评分会写出 `evaluation.json`。有温度参考时还会生成与上面两图同格式的 `temperature_error_3d.png`，详见[绘图代码](src/plots.py)。缺少参考场的项目列在 `missing` 中。使用 `--same-flow-check` 可检查冻结流速下的热离散方程，该诊断只反映同一流场上的数值偏差。
