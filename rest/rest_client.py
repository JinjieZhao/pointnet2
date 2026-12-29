import numpy as np
import requests

from part_seg.clouds import HOST, REST_PORT, clouds, parser, report


def segment(dataset, host=HOST, port=REST_PORT, method="POST"):
    url = f"http://{host}:{port}/point"
    with requests.Session() as session:
        session.trust_env = False  # Keep loopback traffic off system HTTP proxies.
        for data in dataset:
            response = session.request(method, url, json={"ndarray": data.tolist()}, timeout=60)
            response.raise_for_status()
            yield np.asarray(response.json()["ndarray"], dtype=np.int32)


if __name__ == "__main__":
    cli = parser(REST_PORT, samples=True)
    cli.add_argument("--method", choices=["GET", "POST"], default="POST")
    args = cli.parse_args()
    for labels in segment(clouds(args), args.host, args.port, args.method):
        report(labels)
