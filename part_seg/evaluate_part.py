"""Single-cloud SSG inference, shared by both transports."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .clouds import clouds, parser, report
from .part_dataset_all_normal import SEG_CLASSES, pc_normalize

PARTS = {label: labels for labels in SEG_CLASSES.values() for label in labels}


def prepare_cloud(data, npoints):
    """Use XYZ and normals, optionally restrict classes by the first ShapeNet label."""
    cloud = np.asarray(data)
    if cloud.shape not in ((npoints, 6), (npoints, 7)) or cloud.dtype.kind not in "iuf":
        raise ValueError(f"Expected a numeric ({npoints}, 6) or ({npoints}, 7) cloud")
    if not np.isfinite(cloud).all():
        raise ValueError("Cloud must contain only finite numbers")
    parts = None
    if cloud.shape[1] == 7:
        parts = PARTS.get(cloud[0, 6])
        if parts is None:
            raise ValueError("Expected a ShapeNet part label in 0..49")
    features = cloud[:, :6].astype(np.float64)
    features[:, :3] = pc_normalize(features[:, :3])
    features = features.astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Coordinates or normals out of range")
    return features[None], parts


@contextmanager
def predictor(num_point=2048, *, checkpoint=None, allow_random_init=False):
    if checkpoint is None and not allow_random_init:
        raise ValueError("Supply --checkpoint PREFIX or use --allow-random-init for a demo")
    if checkpoint is not None and not Path(f"{checkpoint}.index").is_file():
        raise FileNotFoundError(f"Missing {checkpoint}.index. Check the checkpoint prefix.")

    import tensorflow.compat.v1 as tf
    from models import pointnet2_part_seg as model

    graph = tf.Graph()
    with graph.as_default():
        if checkpoint is None:
            tf.set_random_seed(2020)
        inputs, _ = model.placeholder_inputs(1, num_point)
        logits, _ = model.get_model(inputs, tf.constant(False))
        if checkpoint is None:
            init = tf.global_variables_initializer()
        else:
            saver = tf.train.Saver()

    with tf.Session(graph=graph, config=tf.ConfigProto(allow_soft_placement=True)) as session:
        if checkpoint is None:
            print("DEMO: random weights, predictions have no semantic meaning.", flush=True)
            session.run(init)
        else:
            saver.restore(session, str(checkpoint))

        def predict(data):
            features, parts = prepare_cloud(data, num_point)
            scores = session.run(logits, {inputs: features})
            if parts is None:
                return scores.argmax(axis=2).astype(np.int32)
            return np.take(np.asarray(parts, np.int32), scores[:, :, parts].argmax(axis=2))

        yield predict


def from_args(args):
    return predictor(args.num_point, checkpoint=args.checkpoint,
                     allow_random_init=args.allow_random_init)


if __name__ == "__main__":
    args = parser(samples=True, model=True).parse_args()
    with from_args(args) as predict:
        for data in clouds(args):
            report(predict(data))
