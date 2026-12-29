"""Feature propagation with the original squared-distance convention."""

import tensorflow.compat.v1 as tf

from tf_ops import load_native, squared_distances

interpolate_module = load_native(__file__)


def three_nn(xyz1, xyz2):
    if interpolate_module is not None:
        return interpolate_module.three_nn(xyz1, xyz2)
    dist = squared_distances(xyz1, xyz2)
    # The global abstraction layer has just one point. Missing neighbors
    # have index zero and infinite distance (zero inverse-distance weight).
    padded = tf.pad(dist, [[0, 0], [0, 0], [0, 3]], constant_values=float("inf"))
    values, idx = tf.nn.top_k(-padded, k=3)
    idx = tf.where_v2(idx < tf.shape(dist)[-1], idx, 0)
    return tf.stop_gradient(-values), idx


def three_interpolate(points, idx, weight):
    if interpolate_module is not None:
        return interpolate_module.three_interpolate(points, idx, weight)
    neighbors = tf.gather(points, idx, batch_dims=1)
    return tf.reduce_sum(neighbors * tf.expand_dims(weight, -1), axis=2)


if interpolate_module is not None:
    tf.no_gradient("ThreeNN")

    @tf.RegisterGradient("ThreeInterpolate")
    def _three_interpolate_grad(op, grad):
        return [interpolate_module.three_interpolate_grad(*op.inputs, grad), None, None]
