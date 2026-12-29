"""Neighborhood search and feature gathering for PointNet++."""

import tensorflow.compat.v1 as tf

from tf_ops import load_native, squared_distances

grouping_module = load_native(__file__)


def query_ball_point(radius, nsample, xyz1, xyz2):
    """Take the first nsample hits in input order and repeat the first for padding."""
    if grouping_module is not None:
        return grouping_module.query_ball_point(xyz1, xyz2, radius, nsample)
    distances = squared_distances(xyz2, xyz1)
    n = tf.shape(distances)[-1]
    inside = distances < radius ** 2
    counts = tf.minimum(tf.reduce_sum(tf.cast(inside, tf.int32), axis=-1), nsample)
    # Rank valid indices before the sentinel, even when nsample exceeds n.
    ranks = tf.where_v2(inside, tf.range(n), n)
    ranks = tf.pad(ranks, [[0, 0], [0, 0], [0, nsample]], constant_values=n)
    idx = -tf.nn.top_k(-ranks, k=nsample).values
    first = tf.where_v2(counts > 0, idx[..., 0], 0)
    return tf.where_v2(idx < n, idx, first[..., None]), counts


def select_top_k(k, dist):
    if grouping_module is not None:
        return grouping_module.selection_sort(dist, k)
    idx = tf.argsort(dist, stable=True)
    return idx, tf.gather(dist, idx, batch_dims=2)


def group_point(points, idx):
    if grouping_module is not None:
        return grouping_module.group_point(points, idx)
    return tf.gather(points, idx, batch_dims=1)


def knn_point(k, xyz1, xyz2):
    """Return squared distances and indices of the nearest k points in xyz1."""
    dist = squared_distances(xyz2, xyz1)
    if grouping_module is not None:
        idx, values = select_top_k(k, dist)
        return values[..., :k], idx[..., :k]
    values, idx = tf.nn.top_k(-dist, k=k)
    return -values, idx


if grouping_module is not None:
    tf.no_gradient("QueryBallPoint")
    tf.no_gradient("SelectionSort")

    @tf.RegisterGradient("GroupPoint")
    def _group_point_grad(op, grad):
        return [grouping_module.group_point_grad(*op.inputs, grad), None]
