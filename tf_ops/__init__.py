"""Optional native PointNet++ kernels and graph-mode TensorFlow fallbacks."""

import os
from pathlib import Path
import warnings

import tensorflow.compat.v1 as tf

tf.disable_eager_execution()


def load_native(module_file):
    source = Path(module_file)
    path = source.with_name(source.stem + "_so.so")
    if os.getenv("POINTNET2_FORCE_TF") == "1" or not path.is_file():
        return None
    try:
        return tf.load_op_library(str(path))
    except (OSError, tf.errors.OpError) as exc:
        warnings.warn(f"{path.name} unavailable, using TensorFlow: {exc}", RuntimeWarning)
        return None


def squared_distances(queries, points):
    delta = tf.expand_dims(queries, 2) - tf.expand_dims(points, 1)
    return tf.reduce_sum(tf.square(delta), axis=-1)
