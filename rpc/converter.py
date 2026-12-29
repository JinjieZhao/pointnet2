"""Encode only single, non-pickled .npy arrays on the wire."""

from io import BytesIO

import numpy as np

from .pointnet2_pb2 import PointRequest, PointReply


def _decode(message):
    if not message.ndarray.startswith(b"\x93NUMPY"):
        raise ValueError("Expected .npy data")
    return np.load(BytesIO(message.ndarray), allow_pickle=False)


def _encode(array):
    buf = BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def point_request_to_ndarray(request):
    return _decode(request)


def point_reply_to_ndarray(reply):
    return _decode(reply)


def ndarray_to_point_request(ndarray):
    return PointRequest(ndarray=_encode(ndarray))


def ndarray_to_point_reply(ndarray):
    return PointReply(ndarray=_encode(ndarray))
