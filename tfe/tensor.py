from enum import Enum, auto
from typing import Sequence

import torch


class Op(Enum):
    Input = auto()
    Add = auto()
    Sub = auto()
    Mul = auto()
    Div = auto()
    Exp = auto()
    Pow = auto()
    Neg = auto()
    Matmul = auto()


class Kind(Enum):
    Elementwise = auto()
    Reduction = auto()


class Node:
    def __init__(
        self,
        op: Op,
        inputs: Sequence,
        shape: torch.Size,
        op_kind: Kind = Kind.Elementwise,
    ):
        self.op = op
        self.inputs = inputs
        self.kind = op_kind
        self.shape = shape

    def __repr__(self) -> str:
        return f"Node(op={self.op}, out_shape={tuple(self.shape)}, kind={self.kind})"


class Tracer:
    data: torch.Tensor | None = None
    shape: torch.Size
    _node: Node | None = None

    def __repr__(self) -> str:
        is_leaf = "" if self.data is None else f"data={tuple(self.shape)}, "
        has_node = "" if self.data is not None else f", Node={self._node}"
        return f"Tracer({is_leaf}shape={tuple(self.shape)}{has_node}"

    @staticmethod
    def leaf(data: torch.Tensor):
        ret = Tracer()
        ret.data = data
        ret.shape = data.shape
        ret._node = Node(Op.Input, inputs=[], shape=data.shape)
        return ret

    @staticmethod
    def from_op(
        op: Op,
        out_shape: torch.Size,
        tracers: tuple[Tracer, ...],
        *,
        op_kind: Kind = Kind.Elementwise,
    ) -> "Tracer":
        ret = Tracer()

        ret._node = Node(
            inputs=[x._node for x in tracers],
            op=op,
            shape=out_shape,
            op_kind=op_kind,
        )
        ret.shape = out_shape
        return ret

    def from_scalar(data: float, shape: tuple[int, ...]) -> Tracer:
        return Tracer.leaf(torch.empty(shape).fill_(data))

    def __add__(self, other: "Tracer" | float):
        other = (
            Tracer.from_scalar(other, shape=self.shape)
            if isinstance(other, float)
            else other
        )
        assert type(other) is Tracer
        assert self.shape == other.shape
        return Tracer.from_op(Op.Add, self.shape, (self, other))

    def __sub__(self, other: "Tracer" | float):
        other = (
            Tracer.from_scalar(other, shape=self.shape)
            if isinstance(other, float)
            else other
        )
        assert type(other) is Tracer
        assert self.shape == other.shape
        return Tracer.from_op(Op.Sub, self.shape, (self, other))

    def __mul__(self, other: "Tracer" | float):
        other = (
            Tracer.from_scalar(other, shape=self.shape)
            if isinstance(other, float)
            else other
        )
        assert type(other) is Tracer
        assert self.shape == other.shape
        return Tracer.from_op(Op.Mul, self.shape, (self, other))

    def __truediv__(self, other: "Tracer" | float):
        other = (
            Tracer.from_scalar(other, shape=self.shape)
            if isinstance(other, float)
            else other
        )
        assert type(other) is Tracer
        assert self.shape == other.shape
        return Tracer.from_op(Op.Div, self.shape, (self, other))

    def __pow__(self, other: "Tracer" | float):
        other = (
            Tracer.from_scalar(other, shape=self.shape)
            if isinstance(other, float)
            else other
        )
        assert type(other) is Tracer
        assert self.shape == other.shape
        return Tracer.from_op(Op.Pow, self.shape, (self, other))

    def __matmul__(self, other: "Tracer"):
        out = torch.Size([self.shape[0], other.shape[1]])
        return Tracer.from_op(Op.Matmul, out, (self, other), op_kind=Kind.Reduction)


def zeros(shape: tuple[int, ...]) -> Tracer:
    return Tracer.leaf(torch.zeros(shape))


def ones(shape: tuple[int, ...]) -> Tracer:
    return Tracer.leaf(torch.ones(shape))
