from importlib import import_module

import numpy as np
import pytest
import tensorflow.compat.v1 as tf

from models import pointnet2_part_seg as ssg, pointnet2_part_seg_msg_one_hot as msg
from part_seg.clouds import synthetic_cloud
from part_seg.evaluate_part import predictor, prepare_cloud


@pytest.mark.parametrize("model", [ssg, msg], ids=["ssg", "msg_one_hot"])
def test_forward_and_training(model):
    with tf.Graph().as_default(), tf.Session() as session:
        tf.set_random_seed(42)
        inputs, labels, *category = model.placeholder_inputs(1, 512)
        training = tf.placeholder(tf.bool, shape=())
        logits, _ = model.get_model(inputs, *category, training, bn_decay=tf.constant(.9))
        loss = model.get_loss(logits, labels)
        train = tf.train.GradientDescentOptimizer(1e-4).minimize(loss)
        weights = next(v for v in tf.trainable_variables() if v.name == "fc2/weights:0")
        mean = next(v for v in tf.global_variables() if v.name.endswith("/moving_mean:0"))
        feed = {inputs: synthetic_cloud(512)[None], labels: np.zeros((1, 512), np.int32),
                training: False}
        if category:
            feed[category[0]] = [0]
        session.run(tf.global_variables_initializer())
        result, before = session.run([logits, weights], feed)
        assert result.shape == (1, 512, 50) and np.isfinite(result).all()
        assert not session.run(mean).any()
        feed[training] = True
        value, _ = session.run([loss, train], feed)
        assert np.isfinite(value)
        assert session.run(mean).any()
        after = session.run(weights)
        assert np.isfinite(after).all() and not np.array_equal(before, after)


def test_checkpoint_roundtrip(tmp_path):
    path = str(tmp_path / "model.ckpt")
    cloud = synthetic_cloud(64)
    with tf.Graph().as_default(), tf.Session() as session:
        inputs, _ = ssg.placeholder_inputs(1, 64)
        logits, _ = ssg.get_model(inputs, False)
        session.run(tf.global_variables_initializer())
        expected = session.run(logits, {inputs: prepare_cloud(cloud, 64)[0]})
        tf.train.Saver().save(session, path)
    with predictor(64, checkpoint=path) as predict:
        np.testing.assert_array_equal(predict(cloud), expected.argmax(axis=-1))


def test_weights_must_be_explicit(tmp_path):
    with pytest.raises(ValueError, match="allow-random-init"), predictor():
        pass
    with pytest.raises(FileNotFoundError), predictor(checkpoint=tmp_path / "missing"):
        pass


@pytest.mark.parametrize("name", [
    "pointnet_cls_basic", "pointnet2_cls_ssg", "pointnet2_cls_msg", "pointnet2_sem_seg",
])
def test_other_models(name):
    model = import_module(f"models.{name}")
    with tf.Graph().as_default(), tf.Session() as session:
        xyz, *_ = model.placeholder_inputs(1, 512)
        if name == "pointnet2_sem_seg":
            logits, _ = model.get_model(xyz, False, num_class=21)
            expected = (1, 512, 21)
        else:
            logits, _ = model.get_model(xyz, False)
            expected = (1, 40)
        session.run(tf.global_variables_initializer())
        output = session.run(logits, {xyz: synthetic_cloud(512)[None, :, :3]})
        assert output.shape == expected and np.isfinite(output).all()
