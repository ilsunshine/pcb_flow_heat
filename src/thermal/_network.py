"""十二月十四日基准使用的温度网络与 SG 多尺度残差。"""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from torch import nn


def dense_model(inputs, width):
    """创建全部层可训练的 4 层 SiLU 温度网络，末层从均匀初场出发。"""
    layers = []
    for features in (inputs, width, width, width):
        layers.extend((nn.Linear(features, width), nn.SiLU()))
    last = nn.Linear(width, 1)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class NeuralTemperature(nn.Module):
    """一个流体网络和一个按几何与物性条件化的共享固体网络。"""

    def __init__(self, case, walls, scale, length, width, band, warm):
        """用物理几何及 Fourier 输入编码固定结构，跨不同实体数复用权重形状。"""
        super().__init__()
        self.inlet = case.inlet
        self.scale, self.length = scale, length
        self.register_buffer("lower", torch.tensor([e[0] for e in case.edges]))
        self.register_buffer("upper", torch.tensor([e[-1] for e in case.edges]))
        self.register_buffer("wall", torch.from_numpy(walls))
        self.register_buffer("frequency", torch.arange(1, band + 1) * (2.0 * np.pi))
        span = walls[:, 1] - walls[:, 0]
        source_weight = np.bincount(case.regions.ravel(), minlength=len(case.conductivity))[1:]
        density_scale = max(float(np.average(abs(case.source[1:]), weights=source_weight)), 1.0)
        source = case.source[1:] / density_scale
        desc = np.column_stack(
            [
                np.log1p(case.conductivity[1:] / case.conductivity[0]),
                np.sign(source) * np.log1p(abs(source)),
                np.log1p(span / length),
            ]
        )
        self.register_buffer("descriptor", torch.from_numpy(desc))
        self.fluid = dense_model(6 + 6 * band, width)
        self.solid = dense_model(11 + 6 * band, width)
        self.mean = nn.Parameter(torch.tensor(float(warm)))

    def encode(self, local):
        """由无量纲的局部坐标编码成可训练网络所用特征。"""
        phase = local[:, :, None] * self.frequency
        return torch.cat((local, phase.sin().flatten(1), phase.cos().flatten(1)), dim=1)

    def wall_features(self, point):
        """计算每个流体点到固体并集的有向距离和可微的热边界层包络。"""
        box = self.wall
        offset = torch.maximum(box[:, 0] - point[:, None], point[:, None] - box[:, 1])
        signed = torch.where(
            (offset > 0.0).any(dim=2),
            torch.linalg.vector_norm(offset.clamp_min(0.0), dim=2),
            offset.amax(dim=2),
        )
        distance = signed.amin(dim=1, keepdim=True) / self.length
        board = signed[:, :1] / self.length
        return torch.cat(
            (torch.tanh(distance), torch.tanh(board), torch.exp(-distance.clamp_min(0.0))), dim=1
        )

    def fluid_inputs(self, point, distances=None):
        """构造不依赖网络参数的位置特征与硬入口包络。"""
        x = (point - self.lower) / (self.upper - self.lower)
        if distances is None:
            geo = self.wall_features(point)
        else:
            distance, board = (distances / self.length).split(1, dim=1)
            geo = torch.cat((torch.tanh(distance), torch.tanh(board), torch.exp(-distance)), dim=1)
        inlet_lift = -torch.expm1(-(point[:, :1] - self.lower[0]) / self.length)
        return torch.cat((self.encode(x), geo), dim=1), inlet_lift, geo[:, 2:]

    def fluid_rise(self, point):
        """计算流体温升并硬施加入口给温。"""
        inputs, inlet_lift, near_wall = self.fluid_inputs(point)
        return self.scale * inlet_lift * (self.fluid(inputs) + near_wall * self.mean)

    def solid_inputs(self, point, region):
        """从区域编号、几何和物性构造固定输入。"""
        idx = region - 1
        lower, upper = self.wall[idx, 0], self.wall[idx, 1]
        local = (point - lower) / (upper - lower)
        global_coords = (point - self.lower) / (self.upper - self.lower)
        return torch.cat((self.encode(local), global_coords, self.descriptor[idx]), dim=1)

    def solid_rise(self, point, region):
        """用同一个固体网络评估所有材料域，保留同尺度的可训练平均温升。"""
        return self.scale * (self.mean + self.solid(self.solid_inputs(point, region)))


class DiscreteResidual:
    """在完整物理网格上计算残差，并用区域保留的粗网格校正温度尺度。"""

    def __init__(self, operator, model, device, dtype, wall_bins, wall_distances=None):
        """缓存有限邻接和粗算子的因子，不预先求解任何目标温度。"""
        self.operator = operator
        case = operator.case
        mat = operator.matrix.tocsr()
        diag = mat.diagonal()
        values = mat.tocoo()
        off = values.row != values.col
        rows, cols, coeff = values.row[off], values.col[off], values.data[off]
        counts = np.bincount(rows, minlength=len(diag))
        ends = np.concatenate(([0], counts.cumsum()))
        within_row = np.arange(len(rows)) - ends[rows]
        indices = np.broadcast_to(np.arange(len(diag))[:, None], (len(diag), counts.max())).copy()
        weights = np.zeros_like(indices, dtype=float)
        indices[rows, within_row], weights[rows, within_row] = cols, coeff
        self.indices = torch.as_tensor(indices, device=device)
        self.coeff = torch.as_tensor(weights, dtype=dtype, device=device)
        self.diag = torch.as_tensor(diag, dtype=dtype, device=device)
        self.row_sum = torch.as_tensor(np.asarray(mat.sum(axis=1)).ravel(), dtype=dtype, device=device)
        self.source = torch.as_tensor(operator.source, dtype=dtype, device=device)
        self.coords = torch.as_tensor(operator.centers, dtype=dtype, device=device)
        self.regions = torch.as_tensor(case.regions.ravel().astype("int64"), device=device)
        self.fluid = self.regions == 0
        self.solid = ~self.fluid
        self.fluid_index = self.fluid.nonzero().flatten()
        self.solid_index = self.solid.nonzero().flatten()
        distances = (
            torch.as_tensor(wall_distances, dtype=dtype, device=device)
            if wall_distances is not None
            else None
        )
        self.fluid_features, self.inlet_lift, self.near_wall = model.fluid_inputs(
            self.coords[self.fluid_index], distances
        )
        self.solid_features = model.solid_inputs(
            self.coords[self.solid_index], self.regions[self.solid_index]
        )
        self.volume = torch.as_tensor(operator.volume, dtype=dtype, device=device)
        grouped = np.indices(case.regions.shape).reshape(3, -1).T
        block_counts = np.array((8, 6, 8) if wall_bins else (6, 5, 6))
        separation = np.maximum(1, (np.asarray(case.regions.shape) + block_counts - 1) // block_counts)
        wall_layer = np.zeros(len(diag), dtype=np.int64)
        if wall_bins:
            distance_feature = self.fluid_features[:, -3].cpu().numpy()
            wall_layer[self.fluid_index.cpu().numpy()] = np.digitize(
                distance_feature, np.tanh((0.25, 0.65, 1.3, 2.5))
            )
        _, groups = np.unique(
            np.column_stack((grouped // separation, case.regions.ravel(), wall_layer)),
            axis=0,
            return_inverse=True,
        )
        groups = groups.reshape(-1)
        count = int(groups.max()) + 1
        projection = coo_matrix(
            (np.ones(len(diag)), (np.arange(len(diag)), groups)), shape=(len(diag), count)
        ).tocsc()
        coarse = (projection.T @ mat @ projection).tocsc()
        factor = splu(coarse)
        self.inverse = torch.as_tensor(factor.solve(np.eye(count)), dtype=dtype, device=device)
        self.groups = torch.as_tensor(groups, device=device)
        self.n_group = count
        self.n_region = len(case.conductivity)
        volume_source = getattr(operator, "volume_source_W", operator.source)
        self.region_source = self.source.new_zeros(self.n_region).index_add_(
            0, self.regions, self.source.new_tensor(volume_source)
        )
        self.total_source = power_scale(operator)
        x = (self.coords[:, 0] - case.edges[0][0]) / (case.edges[0][-1] - case.edges[0][0])
        self.slab = (4 * x[self.fluid]).to(torch.long).clamp(max=3)

    def apply(self, rise):
        """在点值差上应用守恒算子，避免相邻高导热区的抵消误差。"""
        return ((rise[self.indices] - rise[:, None]) * self.coeff).sum(1) + self.row_sum * rise

    def correction(self, r):
        """进行两次局部松弛与一次粗网格残差校正。"""
        z = 0.7 * r / self.diag
        remainder = r - self.apply(z)
        grouped = r.new_zeros(self.n_group).index_add_(0, self.groups, remainder)
        z = z + (self.inverse @ grouped)[self.groups]
        return z + 0.7 * (r - self.apply(z)) / self.diag

    def predict(self, model):
        """一个向量包含原顺序的流体及所有固体单元中心温升。"""
        rise = self.coords.new_zeros(len(self.coords))
        fluid_rise = (
            model.scale * self.inlet_lift * (model.fluid(self.fluid_features) + self.near_wall * model.mean)
        )
        solid_rise = model.scale * (model.mean + model.solid(self.solid_features))
        rise[self.fluid_index] = fluid_rise.flatten()
        rise[self.solid_index] = solid_rise.flatten()
        return rise

    def moments(self, r):
        """以完整区域和流向四段的净瓦特差区分入口、界面与出口输运。"""
        region = r.new_zeros(self.n_region).index_add_(0, self.regions, r)
        slabs = r.new_zeros(4).index_add_(0, self.slab, r[self.fluid_index])
        return region, slabs

    def loss(self, model, weights):
        """组合校正场、体单元、主要热源和流向分段守恒。"""
        rise = self.predict(model)
        r = self.apply(rise) - self.source
        z = self.correction(r)
        local = ((r / self.diag / model.scale).square() * self.volume).sum() / self.volume.sum()

        def mean_square(values, where):
            """对单个物理域按实体体积积分校正误差。"""
            volume = self.volume[where]
            return ((values[where] / model.scale).square() * volume).sum() / volume.sum()

        region, slabs = self.moments(r)
        key = self.region_source.abs() > 0.01 * self.total_source
        ref = torch.where(key, self.region_source.abs(), self.total_source)
        importance = torch.where(key, ref / self.total_source, 0.15)
        power = ((region / ref).square() * importance).sum() / importance.sum()
        loss = {
            "preconditioned_K": 0.5 * (mean_square(z, self.fluid_index) + mean_square(z, self.solid_index)),
            "local_cell_K": local,
            "regional_power": power,
            "segment_power": (4 * slabs / self.total_source).square().mean(),
        }
        if weights["direction"] > 0:
            # 迭代残差给出方向，每一步仍从实时预测重新计算。
            defect = rise - (rise - z).detach()
            loss["preconditioned_K"] = 0.5 * (
                mean_square(defect, self.fluid_index) + mean_square(defect, self.solid_index)
            )
        loss["total"] = (
            loss["preconditioned_K"]
            + weights["local"] * local
            + weights["regional"] * power
            + weights["segment"] * loss["segment_power"]
        )
        return loss


def power_scale(operator):
    """用实际体热源及给定 Neumann 通量定义功率尺度。"""
    source = np.abs(getattr(operator, "volume_source_W", operator.source)).sum()
    exterior = np.abs(getattr(operator, "prescribed_neumann_W", 0.0)).sum()
    return max(float(source + exterior), 1e-12)
