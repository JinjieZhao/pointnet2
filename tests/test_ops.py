from importlib import import_module

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from tf_ops import load_native
from tf_ops.grouping.tf_grouping import group_point, knn_point, query_ball_point
from tf_ops.sampling.tf_sampling import farthest_point_sample, gather_point

interp = import_module("tf_ops.3d_interpolation.tf_interpolate")


def test_missing_or_incompatible_library(monkeypatch, tmp_path):
    monkeypatch.delenv("POINTNET2_FORCE_TF")
    source = tmp_path / "tf_sampling.py"
    assert load_native(source) is None
    (tmp_path / "tf_sampling_so.so").touch()

    def incompatible(path):
        raise tf.errors.NotFoundError(None, None, "ABI mismatch")

    monkeypatch.setattr(tf, "load_op_library", incompatible)
    with pytest.warns(RuntimeWarning, match="ABI mismatch"):
        assert load_native(source) is None


def line(xs):
    x = tf.constant(xs, tf.float32)
    return tf.stack([x, tf.zeros_like(x), tf.zeros_like(x)], axis=-1)


def test_batched_fps_and_gather():
    with tf.Graph().as_default(), tf.Session() as session:
        xyz = line([[0, 2, 5, 9], [10, 1, 8, 4]])
        idx = farthest_point_sample(4, xyz)
        order, points = session.run([idx, gather_point(xyz, idx)])
    np.testing.assert_array_equal(order, [[0, 3, 2, 1], [0, 1, 3, 2]])
    np.testing.assert_array_equal(points[..., 0], [[0, 9, 5, 2], [10, 1, 4, 8]])


def test_ball_input_order_boundary_padding_and_empty():
    with tf.Graph().as_default(), tf.Session() as session:
        xyz = line([[4, 1, 0, 2]])
        q = line([[0, 3, 10]])
        idx, count = query_ball_point(2., 5, xyz, q)
        order, counts, groups = session.run([idx, count, group_point(xyz, idx)])
        capped, sizes = session.run(query_ball_point(10., 2, xyz, q))
    np.testing.assert_array_equal(order, [[[1, 2, 1, 1, 1], [0, 3, 0, 0, 0], [0]*5]])
    np.testing.assert_array_equal(counts, [[2, 2, 0]])
    np.testing.assert_array_equal(groups[0, 0, :, 0], [1, 0, 1, 1, 1])
    np.testing.assert_array_equal(capped[0, 0], [0, 1])
    np.testing.assert_array_equal(sizes, [[2, 2, 2]])


def test_knn_and_three_nn_squared_distances():
    with tf.Graph().as_default(), tf.Session() as session:
        xyz, query = line([[9, 3, 6, 0]]), line([[2, 8]])
        for op in (knn_point(3, xyz, query), interp.three_nn(query, xyz)):
            dist, idx = session.run(op)
            np.testing.assert_array_equal(idx, [[[1, 3, 2], [0, 2, 1]]])
            np.testing.assert_allclose(dist, [[[1, 4, 16], [1, 4, 25]]])
        dist, idx = session.run(interp.three_nn(query, line([[1]])))
        np.testing.assert_array_equal(idx, np.zeros((1, 2, 3)))
        np.testing.assert_array_equal(dist[0, 0], [1, np.inf, np.inf])


def test_interpolation_and_repeated_index_gradients():
    with tf.Graph().as_default(), tf.Session() as session:
        feats = tf.constant([[[2., 4.], [6., 8.]]])
        idx = tf.constant([[[0, 1, 0]]])
        result = interp.three_interpolate(feats, idx, [[[.25, .5, .25]]])
        output, grad = session.run([result, tf.gradients(result, feats)[0]])
    np.testing.assert_allclose(output, [[[4, 6]]])
    np.testing.assert_allclose(grad, [[[.5, .5], [.5, .5]]])
