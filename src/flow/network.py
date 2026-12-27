"""共享坐标网络及两种网格的神经残差目标。"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F


class NeuralState(nn.Module):
    """用共享坐标网络表述全部面速度及中心压力。"""

    def __init__(self, op, geometry, width, depth, channels):
        """构造几何距离、多尺度可学习格和共享 SiLU 网络。"""
        super().__init__()
        points = op.points
        low, high = (op.tensor(row) for row in op.grid.bounds)
        position = 2.0 * (points - low) / (high - low) - 1.0
        if geometry is None:
            proximity = op.tensor(_mask_proximity(op.grid))
        else:
            boxes = op.tensor([box for _, box in geometry])
            gap = torch.maximum(
                boxes[None, :, 0, :] - points[:, None, :], points[:, None, :] - boxes[None, :, 1, :]
            ).clamp_min(0.0)
            proximity = torch.exp(-gap / points.new_tensor([0.012, 0.007, 0.007])).prod(dim=-1)
        harmonics = position[..., None] * math.pi * points.new_tensor([1.0, 2.0])
        features = torch.cat(
            (position, proximity, harmonics.sin().flatten(1), harmonics.cos().flatten(1)), dim=-1
        )
        self.register_buffer("sample_locations", position.reshape(1, -1, 1, 1, 3), persistent=False)
        self.register_buffer("features", features, persistent=False)
        self.op = op
        nx, ny, nz = op.grid.cells.tolist()
        scales = (
            (max(2, nz // 4), max(2, ny // 4), max(2, nx // 4)),
            (max(2, nz // 2), max(2, ny // 2), max(2, nx // 2)),
            (nz + 1, ny + 1, nx + 1),
        )
        self.lattices = nn.ParameterList(
            nn.Parameter(0.01 * torch.randn(1, channels, *size, device=points.device)) for size in scales
        )
        dimensions = (features.shape[1] + len(scales) * channels, *([width] * depth), 4)
        layers = []
        for i, (n_in, n_out) in enumerate(zip(dimensions[:-1], dimensions[1:], strict=True)):
            dense = nn.Linear(n_in, n_out, device=points.device)
            layers.append(dense)
            if i < len(dimensions) - 2:
                layers.append(nn.SiLU())
            else:
                with torch.no_grad():
                    dense.weight.mul_(0.02)
                    dense.bias.zero_()
        self.network = nn.Sequential(*layers)

    def forward(self):
        """预测自由面速度和出口规约下的中心压力，不读取任何内部场。"""
        op = self.op
        features = [
            F.grid_sample(
                layer, self.sample_locations, mode="bilinear", padding_mode="border", align_corners=True
            )
            .view(layer.shape[1], -1)
            .T
            for layer in self.lattices
        ]
        state = self.network(torch.cat((self.features, *features), dim=-1))
        velocity = op.corrected(op.scale_u * state[op.u_rows, op.component])
        n = op.grid.nvelocity
        p_gate = 0.5 * (1.0 - self.features[n:, 0])
        return velocity, op.pressure_lift + op.scale_p * p_gate * state[n:, 3]


def _mask_proximity(grid):
    """直接从固流面及外壁生成三个物理距离特征，独立于器件数量。"""
    walls = []
    for axis in range(3):
        fixed_interface = np.diff(grid.fluid, axis=axis)
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        walls.append(grid.face_coords[axis][np.pad(fixed_interface, pad).ravel()])
    points = np.vstack(
        [*(grid.face_coords[a][grid.active[a]] for a in range(3)), grid.coords[grid.fluid_ids]]
    )
    span = np.ptp(grid.bounds, axis=0)
    if any(len(part) for part in walls):
        distance = cKDTree(np.vstack(walls) / span).query(points / span)[0]
        solid = np.exp(-distance / 0.12)
    else:
        solid = np.zeros(len(points))
    side_dist = np.minimum(points[:, 1:] - grid.bounds[0, 1:], grid.bounds[1, 1:] - points[:, 1:]) / span[1:]
    return np.column_stack((solid, np.exp(-side_dist / 0.12)))


class MultiScaleResidual:
    """在细点之外以粗尺度控制低频方程缺陷。"""

    def __init__(self, op):
        """固定各尺度的体积和速度分量分组。"""
        self.op = op
        n = op.grid.nvelocity
        integer_xyz = ((op.points - op.tensor(op.grid.bounds[0])) / op.tensor(op.grid.spacing)).floor().long()
        self.groups = []
        for stride in (2, 4):
            coarse = integer_xyz // stride
            rows = (torch.cat((coarse[:n], op.component[:, None]), dim=1), coarse[n:])
            grouping = [
                torch.unique(part, dim=0, return_inverse=True, return_counts=True)[1:] for part in rows
            ]
            self.groups.append((0.125 * stride**2, grouping))

    def __call__(self, momentum, div):
        """归一化动量及连续性并添加粗区均值平方。"""
        r = momentum * (self.op.scale_x / self.op.scale_p)
        d = div * (self.op.scale_x / self.op.scale_u)
        values = [(r.square() * self.op.volume).mean(), d.square().mean()]
        for weight, groups in self.groups:
            for axis, (result, (index, counts)) in enumerate(zip((r, d), groups, strict=True)):
                mean = result.new_zeros(len(counts)).index_add(0, index, result) / counts
                values[axis] = values[axis] + weight * mean.square().mean()
        return values


class BalanceLoss:
    """同时控制体积加权局部和多尺度净动量及质量缺陷。"""

    def __init__(self, op):
        """保存不同尺度固定区域的体积权，不生成与网络相关的配点。"""
        g = op.grid
        n = g.nvelocity
        boxes = np.vstack(g.indices)
        inner = np.column_stack(np.unravel_index(g.fluid_ids, tuple(g.cells)))
        self.op = op
        self.groups = []
        for stride in (2, 4):
            keys = (
                torch.cat((op.index(boxes // stride), op.component[:, None]), dim=1),
                op.index(inner // stride),
            )
            pairs = []
            for key, weight in zip(keys, (op.volume, op.mass_weight), strict=True):
                group = torch.unique(key, dim=0, return_inverse=True)[1]
                bulk = weight.new_zeros(int(group.max()) + 1).index_add(0, group, weight)
                pairs.append((group, bulk, weight))
            self.groups.append((0.125 * stride**2, pairs))

    def __call__(self, r, d):
        """把动量及散度按同一套物理尺度和体积权归一化。"""
        op = self.op
        fields = (r / op.acceleration, d * op.scale_x / op.scale_u)
        terms = [
            (value.square() * w).mean() for value, w in zip(fields, (op.volume, op.mass_weight), strict=True)
        ]
        for factor, pairs in self.groups:
            for i, (value, (ids, volume, weight)) in enumerate(zip(fields, pairs, strict=True)):
                mass = volume.new_zeros(len(volume)).index_add(0, ids, value * weight)
                terms[i] += factor * (mass.square() / volume).sum() / volume.sum()
        return terms
