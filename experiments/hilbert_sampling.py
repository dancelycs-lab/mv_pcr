"""LDS-Hilbert baseline. Match the upstream 3-D Hilbert ordering and BDS ranks."""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from sklearn.preprocessing import MinMaxScaler


@lru_cache(maxsize=5)
def _curve(order):
    # Decode the transposed Hilbert indices with Skilling's Gray-code transform.
    code = np.arange(8**order)
    xyz = np.zeros((len(code), 3), dtype=np.int64)
    for bit in range(order):
        for axis in range(3):
            xyz[:, axis] |= ((code >> (3 * bit + 2 - axis)) & 1) << bit
    last = xyz[:, 2] >> 1
    xyz[:, 2] ^= xyz[:, 1]
    xyz[:, 1] ^= xyz[:, 0]
    xyz[:, 0] ^= last
    for bit in range(1, order):
        mask = (1 << bit) - 1
        for axis in (2, 1, 0):
            reflect = (xyz[:, axis] & (1 << bit)) != 0
            swap = (xyz[:, 0] ^ xyz[:, axis]) & mask
            xyz[:, axis] ^= np.where(reflect, 0, swap)
            xyz[:, 0] ^= np.where(reflect, mask, swap)
    return cKDTree((xyz + 0.5) / 2**order)


def sample_hilbert(p, k):
    points = MinMaxScaler().fit_transform(p)
    curve = _curve(max(1, round(np.log(len(p)) / np.log(8))))
    vertex = curve.query(points)[1]

    def projection(segment):
        start = curve.data[segment]
        delta = curve.data[segment + 1] - start
        t = ((points - start) * delta).sum(1) / (delta * delta).sum(1)
        t = t.clip(0, 1)
        error = ((points - (start + t[:, None] * delta)) ** 2).sum(1)
        return t, error

    prev = np.maximum(vertex - 1, 0)
    following = np.minimum(vertex, curve.n - 2)
    u, a = projection(prev)
    v, b = projection(following)
    # Exactly equidistant points take the outgoing segment.
    order = np.lexsort((np.where(a < b, u, v), np.where(a < b, prev, following)))
    ranks = np.argsort(np.argsort(np.arange(1, len(p) + 1) * np.e % 1))
    return p[order[ranks[:k]]]
