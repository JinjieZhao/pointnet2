import json

import numpy as np
import pytest

from part_seg.clouds import clouds, parser
from part_seg.evaluate_part import prepare_cloud


def test_shapenet_source(tmp_path):
    (tmp_path / "synsetoffset2category.txt").write_text("Chair 03001627\n")
    split = tmp_path / "train_test_split"
    split.mkdir()
    for name in ("train", "val", "test"):
        items = ["shape_data/03001627/a"] if name == "test" else []
        (split / f"shuffled_{name}_file_list.json").write_text(json.dumps(items))
    category = tmp_path / "03001627"
    category.mkdir()
    np.savetxt(category / "a.txt", [[1, 0, 0, 0, 0, 1, 13]])
    args = parser(samples=True).parse_args(["--dataset", str(tmp_path), "--num-point", "8"])
    cloud, = clouds(args)
    assert cloud.shape == (8, 7)
    features, parts = prepare_cloud(cloud, 8)
    assert parts == [12, 13, 14, 15]
    np.testing.assert_array_equal(features[0, :, :3], 0)
    np.testing.assert_array_equal(features[0, :, 5], 1)


def test_synthetic_defaults_and_normalization():
    args = parser(samples=True).parse_args([])
    cloud, = clouds(args)
    assert cloud.shape == (2048, 6)
    x, parts = prepare_cloud(cloud, 2048)
    assert parts is None
    np.testing.assert_allclose(x[0, :, :3].mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(x[0, :, :3], axis=1).max(), 1)
    np.testing.assert_array_equal(x[0, :, 3:], cloud[:, 3:])


def test_nonfinite_or_invalid_label():
    for label in (np.inf, np.nan, 1.2, -1, 50):
        with pytest.raises(ValueError):
            prepare_cloud([[0, 0, 0, 1, 0, 0, label]], 1)
