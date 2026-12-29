"""Batched sampling. FPS starts at point zero, as in the CUDA kernel."""

import tensorflow.compat.v1 as tf

from tf_ops import load_native

sampling_module = load_native(__file__)


def prob_sample(inp, inpr):
    if sampling_module is not None:
        return sampling_module.prob_sample(inp, inpr)
    cumulative = tf.cumsum(inp, axis=1)
    return tf.searchsorted(cumulative, inpr * cumulative[:, -1:])


def gather_point(inp, idx):
    if sampling_module is not None:
        return sampling_module.gather_point(inp, idx)
    return tf.gather(inp, idx, batch_dims=1)


def farthest_point_sample(npoint, inp):
    if sampling_module is not None:
        return sampling_module.farthest_point_sample(inp, npoint)
    inp = tf.convert_to_tensor(inp)
    # Store only the nearest sampled distance for each point, not an N x N matrix.
    nearest = tf.fill(tf.shape(inp)[:2], tf.constant(float("inf"), inp.dtype))
    current = tf.zeros(tf.shape(inp)[:1], tf.int32)
    samples = tf.TensorArray(tf.int32, size=npoint, element_shape=current.shape)

    def step(i, current, nearest, samples):
        center = tf.gather(inp, current, batch_dims=1)
        distance = tf.reduce_sum(tf.square(inp - center[:, None, :]), axis=-1)
        nearest = tf.minimum(nearest, distance)
        following = tf.argmax(nearest, axis=1, output_type=tf.int32)
        return i + 1, following, nearest, samples.write(i, current)

    _, _, _, samples = tf.while_loop(
        lambda i, *_: i < npoint, step, (0, current, nearest, samples),
        parallel_iterations=1,
    )
    return tf.transpose(samples.stack())


if sampling_module is not None:
    tf.no_gradient("ProbSample")
    tf.no_gradient("FarthestPointSample")

    @tf.RegisterGradient("GatherPoint")
    def _gather_point_grad(op, grad):
        return [sampling_module.gather_point_grad(*op.inputs, grad), None]
