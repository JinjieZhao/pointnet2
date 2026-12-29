from concurrent.futures import ThreadPoolExecutor

import grpc

from rpc import converter, pointnet2_pb2_grpc
from .clouds import GRPC_PORT, HOST, loopback, parser
from .evaluate_part import from_args


class Server(pointnet2_pb2_grpc.PointServicer):
    def __init__(self, predict):
        self.predict = predict

    def Segment(self, request_iterator, context):
        for request in request_iterator:
            try:
                cloud = converter.point_request_to_ndarray(request)
                labels = self.predict(cloud)
            except (ValueError, TypeError, EOFError, OverflowError):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid point cloud")
            yield converter.ndarray_to_point_reply(labels)


def create_server(predict, host=HOST, port=GRPC_PORT):
    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    pointnet2_pb2_grpc.add_PointServicer_to_server(Server(predict), server)
    bound = server.add_insecure_port(f"{loopback(host)}:{port}")
    return server, bound


def serve():
    args = parser(GRPC_PORT, model=True).parse_args()
    with from_args(args) as predict:
        server, port = create_server(predict, args.host, args.port)
        server.start()
        print(f"gRPC listening on {args.host}:{port}", flush=True)
        try:
            server.wait_for_termination()
        except KeyboardInterrupt:
            pass
        finally:
            server.stop(1).wait()


if __name__ == "__main__":
    serve()
