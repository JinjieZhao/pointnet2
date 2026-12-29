from io import BytesIO

import numpy as np
import pytest

from rpc import converter as codec, pointnet2_pb2 as pb


@pytest.mark.parametrize("encode,decode,kind", [
    (codec.ndarray_to_point_request, codec.point_request_to_ndarray, pb.PointRequest),
    (codec.ndarray_to_point_reply, codec.point_reply_to_ndarray, pb.PointReply),
])
def test_array_codec(encode, decode, kind):
    for array in (np.arange(42, dtype=np.float32).reshape(6, 7), np.array([[1, 2]], np.int32)):
        result = decode(kind.FromString(encode(array).SerializeToString()))
        np.testing.assert_array_equal(result, array, strict=True)

    unsafe = np.array([{"label": 1}], dtype=object)
    buf = BytesIO()
    np.save(buf, unsafe, allow_pickle=True)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        decode(kind(ndarray=buf.getvalue()))
    with pytest.raises(ValueError):
        encode(unsafe)
    with pytest.raises(ValueError):
        decode(kind(ndarray=b"not an array"))
