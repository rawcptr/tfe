from collections import defaultdict
from functools import wraps
from typing import Callable

from numpy import extract

from .tensor import Node, Tracer


def compile(fn: Callable[..., Tracer]):
    @wraps(fn)
    def wrapper(*inputs: Tracer | float | int):
        retval = fn(*inputs)
        if retval._node is None:
            return []
        graph, consumers = extract_graph(retval._node)
        print(*graph, '\n', '\n', sep="\n")
        for k, v in consumers.items():
            print(f"{k} = {v}")
        return graph

    return wrapper


def extract_graph(node: Node) -> tuple[list[Node], dict[Node, list[Node]]]:
    nodes = _toposort(node)
    consumers = defaultdict(list)
    for node in nodes:
        for inp in node.inputs:
            consumers[inp].append(node)
    return nodes, consumers


def _toposort(node: Node) -> list[Node]:
    topo: list[Node] = []
    visited: set[Node] = set()

    def build_topo(v: Node):
        if v not in visited:
            visited.add(v)
            # inputs are all tracers
            for child in v.inputs:
                build_topo(child)
            topo.append(v)

    build_topo(node)
    return topo
