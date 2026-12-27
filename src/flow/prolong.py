"""pcb1/pcb2 的二倍嵌套通量与压力细分。"""
from __future__ import annotations

from itertools import product

import numpy as np


def _faces(grid, velocity):
    """将按分量压紧的自由面速度恢复为三组完整面场。"""
    return tuple(v.reshape(s) for v, s in zip(grid.full_faces(velocity), grid.shapes, strict=True))


def _pack(grid, fields):
    """从给定网格的完整面场按登记顺序提取自由面。"""
    return np.concatenate([v.ravel()[ids] for v, ids in zip(fields, grid.active, strict=True)])


def _expand_cells(x):
    """将每个父格的量复制到八个子格。"""
    return x.repeat(2, 0).repeat(2, 1).repeat(2, 2)


def _check_pair(coarse, fine):
    """要求均匀、套嵌且流体标签与开口完全相同的二倍网格。"""
    if (
        not np.array_equal(fine.cells, 2 * coarse.cells)
        or not np.array_equal(fine.fluid, _expand_cells(coarse.fluid))
        or not coarse.fluid[[0, -1]].all()
    ):
        raise ValueError("需要二倍套嵌流体网格及完整 x 向开口")
    for a, b, step in zip(coarse.edges, fine.edges, fine.spacing, strict=True):
        if (
            not np.allclose(a, b[::2], atol=1e-13, rtol=0.0)
            or not np.allclose(np.diff(b), step, atol=1e-13, rtol=0.0)
            or step <= 0
        ):
            raise ValueError("仅支持套嵌的均匀轴向网格")
    parent = coarse.fixed[0].reshape(coarse.shapes[0])[0]
    child = fine.fixed[0].reshape(fine.shapes[0])[0]
    if not np.allclose(
        child.reshape(parent.shape[0], 2, parent.shape[1], 2).mean((1, 3)), parent, atol=1e-13, rtol=0.0
    ):
        raise ValueError("细入口与父格给定通量不一致")


def _quarter_slope(field, mask, axis, *, pressure):
    """从相邻有效面或格重建距中心四分之一格的线性增量。"""
    v, live = (np.moveaxis(x, axis, 0) for x in (field, mask))
    left, right = np.roll(v, 1, 0), np.roll(v, -1, 0)
    has_left, has_right = np.roll(live, 1, 0), np.roll(live, -1, 0)
    has_left[0] = has_right[-1] = False
    if pressure:
        # 出口零静压用奇延拓，其他缺邻单侧差分，无邻时斜率为零。
        if axis == 0:
            right[-1], has_right[-1] = -v[-1], True
        slope = np.where(has_left, v - left, 0.0) + np.where(has_right, right - v, 0.0)
        slope /= np.maximum(1, has_left.astype(int) + has_right)
    else:
        # 切向速度在平壁作奇延拓，静压出口作偶延拓。固定法向面不加斜率。
        left = np.where(has_left, left, -v)
        right = np.where(has_right, right, -v)
        if axis == 0:
            right[-1] = v[-1]
        slope = 0.5 * (right - left)
    return np.moveaxis(np.where(live, 0.25 * slope, 0.0), 0, axis)


def _split(field, mask, axes, linear):
    """以正负对称的子块重建守恒地细分给定方向，父块均值不变。"""
    result = np.empty([n * (2 if a in axes else 1) for a, n in enumerate(field.shape)])
    increments = {a: _quarter_slope(field, mask, a, pressure=len(axes) == 3) for a in axes} if linear else {}
    for offsets in product((0, 1), repeat=len(axes)):
        at = [slice(None)] * 3
        sub = field
        for a, offset in zip(axes, offsets, strict=True):
            at[a] = slice(offset, None, 2)
            if linear:
                sub = sub + (2 * offset - 1) * increments[a]
        result[tuple(at)] = sub
    return result


def _initial_faces(coarse, fine, velocity, linear):
    """父面沿切向四分，内部新面取两侧平均，再重施精确的解析入口。"""
    refined = []
    for axis, field in enumerate(_faces(coarse, velocity)):
        mask = coarse.maps[axis].reshape(field.shape) >= 0
        tangent = tuple(a for a in range(3) if a != axis)
        outer = np.moveaxis(_split(field, mask, tangent, linear), axis, 0)
        child = np.empty(fine.shapes[axis])
        dest = np.moveaxis(child, axis, 0)
        dest[::2] = outer
        dest[1::2] = 0.5 * (outer[:-1] + outer[1:])
        if axis == 0:
            child[0] = fine.fixed[0].reshape(child.shape)[0]
        refined.append(child)
    return refined


def _local_matrix(spacing):
    """构造八个子格相对于父格内十二个新面的散度系数。"""
    matrix = np.zeros((8, 12))
    internal = []
    for axis, h in enumerate(spacing):
        for bits in product((0, 1), repeat=2):
            lo = list(bits)
            lo.insert(axis, 0)
            hi = lo.copy()
            hi[axis] = 1
            j = len(internal)
            matrix[np.ravel_multi_index(tuple(lo), (2, 2, 2)), j] = 1.0 / h
            matrix[np.ravel_multi_index(tuple(hi), (2, 2, 2)), j] = -1.0 / h
            internal.append((axis, tuple(slice(bit, None, 2) for bit in hi)))
    return matrix, internal


def _divergence_gap(coarse, fine, parent_u, child_u):
    """返回各子格相对于父格散度的偏差，固体内置零。"""
    parent = np.zeros(coarse.fluid.shape)
    parent[coarse.fluid] = coarse.divergence(parent_u)
    child = np.zeros(fine.fluid.shape)
    child[fine.fluid] = fine.divergence(child_u)
    return child - _expand_cells(parent)


def _correct(coarse, fine, parent_u, fields):
    """仅修正父格内部面，以速度的最小二范数增量恢复父格散度。"""
    gap = _divergence_gap(coarse, fine, parent_u, _pack(fine, fields))
    blocks = gap.reshape(coarse.cells[0], 2, coarse.cells[1], 2, coarse.cells[2], 2)
    rows = blocks.transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8)
    matrix, internal = _local_matrix(fine.spacing)
    update = (-rows @ np.linalg.pinv(matrix).T).reshape(*coarse.cells, 12)
    for i, (axis, at) in enumerate(internal):
        fields[axis][at] += update[..., i]
    return _pack(fine, fields)


def prolong(coarse, fine, velocity, pressure, *, linear=True):
    """输出保散度自由面速度和守恒细分的运动学压力，均以 SI 单位表示。"""
    _check_pair(coarse, fine)
    if (
        np.shape(velocity) != (coarse.nvelocity,)
        or np.shape(pressure) != (coarse.npressure,)
        or not np.isfinite(velocity).all()
        or not np.isfinite(pressure).all()
    ):
        raise ValueError("父格自由面速度或流体格压力无效")
    fields = _initial_faces(coarse, fine, velocity, linear)
    centers = np.zeros(coarse.fluid.shape)
    centers[coarse.fluid] = pressure
    return (
        _correct(coarse, fine, velocity, fields),
        _split(centers, coarse.fluid, (0, 1, 2), linear)[fine.fluid],
    )


def _fine_outlet(coarse, fine, parent_u, fine_u):
    """修正负的出口子面，在每个父面保和，再复用八子格内部守恒修正。"""
    fields = _faces(fine, fine_u)
    outlet = fields[0][-1]
    area = np.prod(fine.spacing[1:])
    negative = outlet < 0.0
    report = {
        "initial_backflow_faces": int(np.count_nonzero(negative)),
        "initial_backflow_m3_s": float(-outlet[negative].sum() * area),
    }
    if not np.any(negative):
        return fine_u, report
    y, z = (int(n) for n in coarse.cells[1:])
    parts = outlet.reshape(y, 2, z, 2)
    total = parts.sum((1, 3), keepdims=True)
    if np.min(total) < -1e-12:
        raise ValueError("父网格存在不可分配的回流父面")
    positive = parts.clip(min=0.0)
    available = positive.sum((1, 3), keepdims=True)
    scale = np.divide(total.clip(min=0.0), available, out=np.zeros_like(total), where=available > 0.0)
    parts[...] = positive * scale
    corrected = _correct(coarse, fine, parent_u, fields)
    return corrected, report
