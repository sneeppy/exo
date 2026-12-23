from collections.abc import Generator, Sequence
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.kimi_k3 import (
    KimiK3DecoderLayer,
    KimiK3DeltaAttention,
    KimiK3MLAAttention,
    KimiK3MLP,
    KimiK3SparseMoE,
)

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.models.kimi_k31.model import Model, PipelineStage
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy
from exo.worker.engines.mlx.sharding.uneven import (
    AllSum,
    slice_axis,
    slice_in,
    slice_out,
    slice_segments,
    unit_range,
)


class KimiK31ShardingStrategy(TensorParallelShardingStrategy):
    """Tensor parallelism via ``kimi_k3.Model.shard``: splits KDA heads, MLA heads
    (``q_b_proj``, ``embed_q``, ``unembed_out``, ``g_proj``, ``o_proj``), MoE routed and
    shared experts; keeps the DSA indexer, router, latent projections and Attention
    Residuals replicated. With ``units``, the same split by each rank's units.
    ``slicing.py`` has the same split by the names of the checkpoint's tensors."""

    def shard_model(
        self, model: nn.Module
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        assert isinstance(model, Model)
        if self.units is not None:
            return (
                yield from _shard_uneven(model, self.group, self.units, self.presliced)
            )

        targs = model.language_model.args
        linear_cfg = targs.linear_attn_config or {}
        kda_heads = int(linear_cfg.get("num_heads", targs.num_attention_heads))
        for name, count in (
            ("attention heads", targs.num_attention_heads),
            ("KDA heads", kda_heads),
            ("moe_intermediate_size", targs.moe_intermediate_size or 0),
            ("intermediate_size", targs.intermediate_size),
        ):
            if count % self.N != 0:
                raise ValueError(
                    f"Kimi K3.1's {count} {name} don't divide by {self.N} ranks"
                )

        model.shard(self.group)
        layers = model.layers
        for i, layer in enumerate(layers):
            mx.eval(layer.parameters())
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
        return model


def _shard_uneven(
    model: Model,
    group: mx.distributed.Group,
    units: Sequence[int],
    presliced: bool = False,
) -> Generator[ModelLoadingResponse, None, Model]:
    """``kimi_k3.Model.shard`` with ``units[rank]`` parts of each layer on each rank.
    ``presliced`` weights are already the rank's part."""
    if len(units) != group.size():
        raise ValueError(f"Got units for {len(units)} ranks, not {group.size()}")
    rank = group.rank()
    layers = model.layers
    for i, layer in enumerate(layers):
        if not presliced:
            _slice_layer(layer, units, rank)
        _set_up_layer(layer, group, units, rank)
        # A tensor is read whole before it is cut. The experts' are by far the largest, so
        # one at a time: a node may not have room for a whole layer besides its own part.
        if isinstance(layer.mlp, KimiK3SparseMoE):
            experts = layer.mlp.switch_mlp
            for projection in (experts.gate_proj, experts.up_proj, experts.down_proj):
                mx.eval(projection.parameters())
                mx.clear_cache()
        mx.eval(layer.parameters())
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
    return model


def _slice_layer(layer: KimiK3DecoderLayer, units: Sequence[int], rank: int) -> None:
    """Cut the layer's weights to the rank's part."""
    if isinstance(layer.self_attn, KimiK3DeltaAttention):
        _slice_kda(layer.self_attn, units, rank)
    else:
        _slice_mla(layer.self_attn, units, rank)

    if isinstance(layer.mlp, KimiK3SparseMoE):
        experts = layer.mlp.switch_mlp
        slice_out(experts.gate_proj, units, rank)
        slice_out(experts.up_proj, units, rank)
        slice_in(experts.down_proj, units, rank)
        if layer.mlp.shared_experts is not None:
            _slice_mlp(layer.mlp.shared_experts, units, rank)
    else:
        _slice_mlp(layer.mlp, units, rank)


def _set_up_layer(
    layer: KimiK3DecoderLayer,
    group: mx.distributed.Group,
    units: Sequence[int],
    rank: int,
) -> None:
    """Make the layer run on the rank's part of its weights, and sum with the others."""
    attn = layer.self_attn
    first_head, end_head = unit_range(units, rank, attn.num_heads)
    attn.num_heads = end_head - first_head
    if isinstance(attn, KimiK3DeltaAttention):
        attn.projection_dim = attn.num_heads * attn.head_dim
        # A depthwise convolution over q, k and v: one group per channel
        cast(nn.Conv1d, attn.qkv_conv.conv).groups = 3 * attn.projection_dim
    attn.o_proj = _all_sum(attn.o_proj, group)

    if isinstance(layer.mlp, KimiK3SparseMoE):
        # The MoE sums the routed and shared experts' outputs over this group itself
        layer.mlp.sharding_group = group
    else:
        layer.mlp.down_proj = _all_sum(layer.mlp.down_proj, group)


def _slice_kda(attn: KimiK3DeltaAttention, units: Sequence[int], rank: int) -> None:
    first_head, end_head = unit_range(units, rank, attn.num_heads)
    head_dim = attn.head_dim

    slice_out(attn.qkv_proj, units, rank, segments=3)
    slice_out(attn.f_b_proj, units, rank)
    slice_out(attn.g_proj if attn.use_full_rank_gate else attn.g_b_proj, units, rank)
    slice_out(attn.b_proj, units, rank)
    slice_in(attn.o_proj, units, rank)

    conv = cast(nn.Conv1d, attn.qkv_conv.conv)
    conv.weight = slice_segments(conv.weight, units, rank, axis=0, segments=3)

    attn.A_log = slice_axis(attn.A_log.reshape(-1), first_head, end_head, 0)
    attn.dt_bias = slice_axis(
        attn.dt_bias.reshape(-1), first_head * head_dim, end_head * head_dim, 0
    )


def _slice_mla(attn: KimiK3MLAAttention, units: Sequence[int], rank: int) -> None:
    first_head, end_head = unit_range(units, rank, attn.num_heads)

    slice_out(attn.q_proj if attn.q_lora_rank is None else attn.q_b_proj, units, rank)
    if attn.use_gate:
        slice_out(attn.g_proj, units, rank)
    slice_in(attn.o_proj, units, rank)

    def own_heads(weight: mx.array) -> mx.array:
        return slice_axis(weight, first_head, end_head, 0)

    # One matrix per head, quantized or not
    attn.embed_q.apply(own_heads)
    attn.unembed_out.apply(own_heads)


def _slice_mlp(mlp: KimiK3MLP, units: Sequence[int], rank: int) -> None:
    slice_out(mlp.gate_proj, units, rank)
    slice_out(mlp.up_proj, units, rank)
    slice_in(mlp.down_proj, units, rank)


def _all_sum(layer: nn.Linear, group: mx.distributed.Group) -> nn.Linear:
    # Called like the linear layer it replaces
    return cast(nn.Linear, cast(object, AllSum(layer, group)))


def pipeline_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: PipelineShardMetadata,
) -> Generator[ModelLoadingResponse, None, nn.Module]:
    """Keep ``[start_layer, end_layer)`` on this rank and pass Attention Residuals
    (``ResidualBlocks`` + hidden state) forward from rank 0 to ``world_size - 1``."""
    assert isinstance(model, Model)
    rank, size = model_shard_meta.device_rank, model_shard_meta.world_size
    assert rank == group.rank() and size == group.size()
    model.set_pipeline_stage(
        PipelineStage(
            group=group,
            start=model_shard_meta.start_layer,
            end=model_shard_meta.end_layer,
            previous_rank=rank - 1 if rank > 0 else None,
            next_rank=rank + 1 if rank < size - 1 else None,
            last_rank=size - 1,
        )
    )
    layers = model.layers
    for i, layer in enumerate(layers):
        mx.eval(layer.parameters())
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=i, total=len(layers))
    return model
