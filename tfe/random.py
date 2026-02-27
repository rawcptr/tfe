import torch

from .tensor import Tracer


def uniform(shape: tuple[int, ...]):
    return Tracer.leaf(torch.rand(shape))


def normal(shape: tuple[int, ...]):
    return Tracer.leaf(torch.randn(shape))
