"""CLI defaults and point sources shared by the local experiment and clients."""

import argparse
from ipaddress import IPv4Address
from pathlib import Path

import numpy as np

from .part_dataset_all_normal import DATA_PATH, list_data

HOST = "127.0.0.1"
GRPC_PORT = 50051
REST_PORT = 5001


def loopback(host):
    if host == "localhost":
        return HOST
    if not IPv4Address(host).is_loopback:
        raise argparse.ArgumentTypeError("Use a loopback address such as 127.0.0.1")
    return host


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def tcp_port(value):
    number = positive(value)
    if number > 65535:
        raise argparse.ArgumentTypeError("Expected a port in 1..65535")
    return number


def parser(port=None, *, samples=False, model=False):
    cli = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cli.add_argument("--num-point", "--num_point", type=positive, default=2048, help="Points per cloud")
    if port:
        cli.add_argument("--host", type=loopback, default=HOST, help="Loopback address")
        cli.add_argument("--port", type=tcp_port, default=port, help="TCP port")
    if samples:
        cli.add_argument("--count", type=positive, default=1, help="Number of clouds")
        source = cli.add_mutually_exclusive_group()
        source.add_argument("--dataset", nargs="?", type=Path, const=DATA_PATH,
                            help="Sample ShapeNet test split (optional root path)")
        source.add_argument("--synthetic", action="store_true", help="Use synthetic clouds (default)")
    if model:
        weights = cli.add_mutually_exclusive_group(required=True)
        weights.add_argument("--checkpoint", "--model_path", help="SSG checkpoint prefix")
        weights.add_argument("--allow-random-init", action="store_true",
                             help="Demo only, initialize random weights")
    return cli


def synthetic_cloud(npoints, seed=0):
    xyz = np.random.default_rng(seed).normal(size=(npoints, 3))
    normals = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return np.column_stack((xyz, normals)).astype(np.float32)


def clouds(args):
    if args.dataset is not None:
        if not (args.dataset / "synsetoffset2category.txt").is_file():
            raise SystemExit(f"ShapeNet not found at {args.dataset}. Use --synthetic for a demo.")
        yield from list_data(args.count, args.num_point, args.dataset)
    else:
        for i in range(args.count):
            yield synthetic_cloud(args.num_point, seed=i)


def report(labels):
    print(f"labels {labels.shape}, first 10: {labels[0, :10].tolist()}")
