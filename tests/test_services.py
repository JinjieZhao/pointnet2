from threading import Event, Thread

import grpc
import numpy as np
import pytest
from werkzeug.serving import make_server

from part_seg.app import create_app
from part_seg.clouds import HOST, parser, synthetic_cloud
from part_seg.evaluate_part import predictor
from part_seg.server import create_server
from rest.rest_client import segment as http_segment
from rpc import converter, pointnet2_pb2 as pb, pointnet2_pb2_grpc as services
from rpc.client import segment as grpc_segment


@pytest.fixture(scope="module")
def predict():
    with predictor(128, allow_random_init=True) as model:
        yield model


@pytest.fixture(scope="module")
def examples(predict):
    cloud = synthetic_cloud(128)
    labeled = np.column_stack((cloud, np.full(128, 12, np.float32)))
    expected = [predict(cloud), predict(labeled)]
    assert expected[0].shape == (1, 128)
    assert np.isin(expected[1], [12, 13, 14, 15]).all()
    return [cloud, labeled], expected


def test_grpc_bidirectional_stream(predict, examples):
    server, port = create_server(predict, port=0)
    server.start()
    try:
        clouds, expected = examples
        actual = list(grpc_segment(clouds, port=port))
        np.testing.assert_array_equal(actual, expected, strict=True)
        with grpc.insecure_channel(f"{HOST}:{port}") as channel:
            stub = services.PointStub(channel)
            first_received = Event()

            def requests():
                yield converter.ndarray_to_point_request(clouds[0])
                # A server that buffers the entire stream would deadlock here.
                assert first_received.wait(timeout=10)
                yield converter.ndarray_to_point_request(clouds[1])

            replies = stub.Segment(requests(), timeout=30)
            np.testing.assert_array_equal(converter.point_reply_to_ndarray(next(replies)), expected[0])
            first_received.set()
            np.testing.assert_array_equal(converter.point_reply_to_ndarray(next(replies)), expected[1])
            assert list(replies) == []
            with pytest.raises(grpc.RpcError) as error:
                list(stub.Segment(iter([pb.PointRequest(ndarray=b"bad")]), timeout=10))
            assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        server.stop(0).wait()


@pytest.mark.parametrize("method", ["POST", "GET"])
def test_http_loopback(predict, examples, method):
    clouds, expected = examples
    with make_server(HOST, 0, create_app(predict)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            actual = list(http_segment(clouds, port=server.server_port, method=method))
            np.testing.assert_array_equal(actual, expected, strict=True)
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("body", [{}, {"ndarray": [[1, 2]]}, {"ndarray": [[None]*6]*128}])
def test_invalid_http_input(predict, body):
    client = create_app(predict).test_client()
    assert client.post("/point", json=body).status_code == 400


def test_loopback_only():
    with pytest.raises(SystemExit):
        parser(5001).parse_args(["--host", "0.0.0.0"])
