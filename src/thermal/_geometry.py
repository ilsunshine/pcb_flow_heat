"""按非均匀网格的实际流固界面计算热网络近壁特征。"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def interface_rectangles(edges, regions):
    """提取每个暴露固体面的中心、半边长和材料编号。"""
    centers = tuple((edge[1:] + edge[:-1]) * 0.5 for edge in edges)
    half_widths = tuple(np.diff(edge) * 0.5 for edge in edges)
    face_centers, extents, solid_ids = [], [], []
    for axis in range(3):
        across = np.moveaxis(regions, axis, 0)
        low, high = across[:-1], across[1:]
        exposed = (low == 0) ^ (high == 0)
        normal, *tangent_indices = np.where(exposed)
        tangent = dict(zip((d for d in range(3) if d != axis), tangent_indices, strict=True))
        points = np.column_stack(
            [edges[d][normal + 1] if d == axis else centers[d][tangent[d]] for d in range(3)]
        )
        widths = np.column_stack(
            [np.zeros(len(normal)) if d == axis else half_widths[d][tangent[d]] for d in range(3)]
        )
        face_centers.append(points)
        extents.append(widths)
        solid_ids.append(np.maximum(low[exposed], high[exposed]))
    return np.concatenate(face_centers), np.concatenate(extents), np.concatenate(solid_ids)


def _distance_to_rectangles(points, centers, extents):
    """用空间索引筛选候选，取点到非均匀界面矩形的最短距离。"""
    tree = cKDTree(centers)
    covering_radius = float(np.linalg.norm(extents, axis=1).max())
    result = np.empty(len(points))
    for begin in range(0, len(points), 512):
        block = points[begin : begin + 512]
        _, closest = tree.query(block)
        bound = np.linalg.norm(np.maximum(np.abs(block - centers[closest]) - extents[closest], 0.0), axis=1)
        # 任何更近的矩形，其中心与查询点的距离都不超过此半径。
        radius = np.nextafter(bound + covering_radius, np.inf)
        candidates = tree.query_ball_point(block, radius)
        rows = np.repeat(np.arange(len(block)), [len(indices) for indices in candidates])
        cols = np.concatenate(candidates).astype(np.intp, copy=False)
        offset = np.maximum(np.abs(block[rows] - centers[cols]) - extents[cols], 0.0)
        np.minimum.at(bound, rows, np.linalg.norm(offset, axis=1))
        result[begin : begin + len(block)] = bound
    return result


def wall_distances(case, coords, board_id):
    """返回各流体点距所有湿壁及选定 PCB 湿壁的距离，单位 m。"""
    centers, extents, solid_ids = interface_rectangles(case.edges, case.regions)
    union = _distance_to_rectangles(coords, centers, extents)
    board = solid_ids == board_id if board_id is not None else np.zeros(len(solid_ids), dtype=bool)
    board_distance = _distance_to_rectangles(coords, centers[board], extents[board]) if board.any() else union
    return np.column_stack((union, board_distance))
