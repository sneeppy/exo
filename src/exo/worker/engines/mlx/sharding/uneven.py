"""Tensor parallelism with unequal shares: slicing a rank's part of a layer's weights.

MLX's ``shard_linear`` gives every rank an equal part. Here each rank gets a whole number of
units (``PlacementRules.tensor_parallel_units``), so nodes with more memory can hold more. The
ranks' results are summed as with equal parts: ``all_sum`` doesn't depend on who computed what.
"""

from collections.abc import Sequence
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.sharding.blocks import CustomMlxLayer, LayerCallable


def unit_range(units: Sequence[int], rank: int, size: int) -> tuple[int, int]:
    """The part ``[start, end)`` of a dimension of ``size`` that ``rank`` holds."""
    total = sum(units)
    if size % total != 0:
        raise ValueError(f"A dimension of {size} doesn't divide into {total} units")
    per_unit = size // total
    start = sum(units[:rank]) * per_unit
    return start, start + units[rank] * per_unit


def slice_axis(weight: mx.array, start: int, end: int, axis: int) -> mx.array:
    """``weight[start:end]`` along ``axis``, in memory of its own so the rest is freed."""
    index = [slice(None)] * weight.ndim
    index[axis] = slice(start, end)
    return mx.contiguous(weight[tuple(index)])


def slice_segments(
    weight: mx.array, units: Sequence[int], rank: int, axis: int, segments: int
) -> mx.array:
    """The rank's part of each of ``segments`` equal parts of ``axis``, e.g. of q, k and v in
    a fused projection."""
    size = int(weight.shape[axis])
    if size % segments != 0:
        raise ValueError(f"A dimension of {size} doesn't divide into {segments} parts")
    segment = size // segments
    start, end = unit_range(units, rank, segment)
    if segments == 1:
        return slice_axis(weight, start, end, axis)
    return mx.concatenate(
        [
            slice_axis(weight, i * segment + start, i * segment + end, axis)
            for i in range(segments)
        ],
        axis=axis,
    )


def _parameter(layer: nn.Module, name: str) -> mx.array | None:
    return cast("mx.array | None", layer.get(name))


def slice_out(
    layer: nn.Module, units: Sequence[int], rank: int, segments: int = 1
) -> None:
    """Keep the rank's outputs of a (quantized, switch) linear layer: whole rows, so any
    quantization works. An nvfp4 ``global_scale`` is per matrix and stays as it is."""
    for name in ("weight", "scales", "biases"):
        value = _parameter(layer, name)
        if value is not None:
            setattr(layer, name, slice_segments(value, units, rank, -2, segments))
    bias = _parameter(layer, "bias")
    if bias is not None:
        layer.bias = slice_segments(bias, units, rank, -1, segments)


def slice_in(layer: nn.Module, units: Sequence[int], rank: int) -> None:
    """Keep the rank's inputs of a (quantized, switch) linear layer. The ranks' outputs must
    then be summed (``AllSum``, or by the module the layer is in)."""
    if _parameter(layer, "bias") is not None:
        # Every rank would add it, and the sum would have it once per rank
        raise ValueError("Can't split the inputs of a layer with a bias")
    weight = _parameter(layer, "weight")
    assert weight is not None
    scales = _parameter(layer, "scales")
    if scales is None:
        start, end = unit_range(units, rank, int(weight.shape[-1]))
        layer.weight = slice_axis(weight, start, end, -1)
        return

    group_size = cast(int, layer.group_size)
    bits = cast(int, layer.bits)
    start, end = unit_range(units, rank, int(scales.shape[-1]) * group_size)
    # A group is quantized together, and always packs into whole 32-bit words
    if start % group_size != 0 or end % group_size != 0:
        raise ValueError(
            f"Inputs {start} to {end} aren't whole quantization groups of {group_size}"
        )
    layer.weight = slice_axis(weight, start * bits // 32, end * bits // 32, -1)
    for name in ("scales", "biases"):
        value = _parameter(layer, name)
        if value is not None:
            sliced = slice_axis(value, start // group_size, end // group_size, -1)
            setattr(layer, name, sliced)


class AllSum(CustomMlxLayer):
    """Sums the outputs of a layer whose inputs are split between the ranks."""

    def __init__(self, layer: LayerCallable, group: mx.distributed.Group):
        super().__init__(layer)
        self.group = group

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        return mx.distributed.all_sum(
            self.original_layer(x, *args, **kwargs), group=self.group
        )
