import grpc

from part_seg.clouds import GRPC_PORT, HOST, clouds, parser, report
from . import converter, pointnet2_pb2_grpc


def segment(dataset, host=HOST, port=GRPC_PORT):
    requests = (converter.ndarray_to_point_request(data) for data in dataset)
    with grpc.insecure_channel(f"{host}:{port}") as channel:
        stub = pointnet2_pb2_grpc.PointStub(channel)
        for reply in stub.Segment(requests):
            yield converter.point_reply_to_ndarray(reply)


if __name__ == "__main__":
    args = parser(GRPC_PORT, samples=True).parse_args()
    for labels in segment(clouds(args), args.host, args.port):
        report(labels)
