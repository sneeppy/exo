"""Kimi K3.1 Pro (text): mlx-lm's Kimi K3 model plus DSA (DeepSeek Sparse Attention)
indexer, EXO pipeline parallelism with Attention Residuals across arbitrary stage
boundaries, and direct ``input_embeddings`` support for Vision.

Provenance:
- DSA indexer and ``DSACache`` adapted from ``it-academy/Kimi-K3.1-Pro-MLX``
  (``mlx_lm_models/kimi_k31.py``, MIT license).
- Base KDA / MLA / latent MoE / Attention Residuals / TP sharding from
  ``mlx_lm.models.kimi_k3`` (Apple Inc., MIT license).
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import kimi_k3
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from exo.worker.runner.bootstrap import logger

FP8_MAX = 448.0
INDEXER_FP8 = os.environ.get("K31_INDEXER_FP8", "0") == "1"
TIMING = os.environ.get("EXO_KIMI_TIMING", "0") == "1"
TIMING_EVERY = int(os.environ.get("EXO_KIMI_TIMING_EVERY", "32"))
TIMING_LAYERS = TIMING and os.environ.get("EXO_KIMI_TIMING_LAYERS", "0") == "1"
TIMING_LAYERS_EVERY = int(os.environ.get("EXO_KIMI_TIMING_LAYERS_EVERY", "8"))
TIMING_LAYERS_REPORT = int(os.environ.get("EXO_KIMI_TIMING_LAYERS_REPORT", "8"))
BENCH = TIMING and os.environ.get("EXO_KIMI_BENCH", "0") == "1"
BENCH_REPS = int(os.environ.get("EXO_KIMI_BENCH_REPS", "50"))


@dataclass
class ModelArgs(kimi_k3.ModelArgs):
    model_type: str = "kimi_k31"
    dsa_config: dict[str, Any] | None = None
    media_placeholder_token_id: int = 163605  # <|media_pad|>

    def __post_init__(self) -> None:
        # kimi_k3.TextArgs.from_dict drops unknown keys, so keep dsa_config first.
        if isinstance(self.text_config, dict) and self.dsa_config is None:
            raw_dsa = self.text_config.get("dsa_config")
            if isinstance(raw_dsa, dict):
                self.dsa_config = cast(dict[str, Any], raw_dsa)
        super().__post_init__()


def _fp8_round_trip(x: mx.array, amax_floor: float) -> mx.array:
    """Per-row FP8 E4M3 quantize + dequantize with a UE8M0 power-of-two scale."""
    xf = x.astype(mx.float32)
    amax = mx.maximum(mx.abs(xf).max(axis=-1, keepdims=True), amax_floor)
    scale = mx.power(2.0, mx.ceil(mx.log2(amax / FP8_MAX)))
    y = mx.clip(xf / scale, -FP8_MAX, FP8_MAX)
    return mx.from_fp8(mx.to_fp8(y), dtype=mx.float32) * scale  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]


class DSACache(CacheList):
    """``CacheList(MLA KVCache, indexer key KVCache)`` exposing the KVCache mask/offset API."""

    def __init__(self) -> None:
        super().__init__(KVCache(), KVCache())

    def _mla(self) -> KVCache:
        return cast(KVCache, self[0])

    @property
    def offset(self) -> int:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self._mla().offset

    def size(self) -> int:
        return self._mla().offset

    def make_mask(
        self, *args: object, **kwargs: object
    ) -> mx.array | Literal["causal"] | None:
        return self._mla().make_mask(*args, **kwargs)

    def empty(self) -> bool:
        return self._mla().offset == 0

    def extract(self, idx: int) -> "DSACache":
        c = DSACache()
        inners = cast(tuple[Any, ...], getattr(self, "caches"))  # noqa: B009
        setattr(c, "caches", tuple(x.extract(idx) for x in inners))  # noqa: B010
        return c


class KimiK31Indexer(nn.Module):
    """DSA sparse-attention indexer: scores all cached keys and selects ``index_topk``."""

    def __init__(self, args: kimi_k3.TextArgs, dsa: dict[str, Any]) -> None:
        super().__init__()
        if dsa.get("index_rope_dim", 0) != 0:
            raise ValueError("kimi_k31: index_rope_dim > 0 is not supported")
        if dsa.get("index_k_norm_type", "layernorm") != "layernorm":
            raise ValueError(
                "kimi_k31: only index_k_norm_type=layernorm is supported"
            )
        if dsa.get("index_topk_freq", 1) != 1:
            raise ValueError("kimi_k31: index_topk_freq != 1 is not supported")
        if args.q_lora_rank is None:
            raise ValueError("kimi_k31: DSA indexer requires q_lora_rank")

        self.n_heads: int = int(cast(int, dsa["index_num_heads"]))
        self.head_dim: int = int(cast(int, dsa["index_head_dim"]))
        self.index_topk: int = int(cast(int, dsa["index_topk"]))
        self.wq_b = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.rms_norm_eps)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)
        self.weight_scale: float = self.head_dim**-0.5 * self.n_heads**-0.5
        self.score_block: int = 4096

    def __call__(
        self,
        x: mx.array,
        qr: mx.array,
        mask: mx.array | None,
        cache: KVCache | None = None,
    ) -> mx.array | None:
        """Top-k key indices ``[B, 1, L, K]``, or ``None`` when all keys fit within top-k."""
        b, seq_len, _ = x.shape
        q = self.wq_b(qr).reshape(b, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x)
        k_norm_w = cast(mx.array, self.k_norm.weight)
        k_norm_b = cast(mx.array, self.k_norm.bias)
        k = mx.fast.layer_norm(
            k.astype(mx.float32),
            k_norm_w.astype(mx.float32),
            k_norm_b.astype(mx.float32),
            self.k_norm.eps,
        ).astype(x.dtype)
        k = k.reshape(b, 1, seq_len, self.head_dim)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, k)
            # Values are unused by the indexer; share the buffer to avoid a copy.
            cache.values = cache.keys
        n_keys = int(k.shape[2])
        if n_keys <= self.index_topk:
            return None

        if INDEXER_FP8:
            q = _fp8_round_trip(q, 1e-10)
            k = _fp8_round_trip(k, 1e-4)
        else:
            q, k = q.astype(mx.float32), k.astype(mx.float32)
        q = q.transpose(0, 2, 1, 3)  # [B, H, L, D]
        w = self.weights_proj(x).astype(mx.float32) * self.weight_scale
        w = w.transpose(0, 2, 1)[..., None]  # [B, H, L, 1]

        best_v: mx.array | None = None
        best_i: mx.array | None = None
        top_k, block = self.index_topk, self.score_block
        for s0 in range(0, n_keys, block):
            s1 = min(n_keys, s0 + block)
            sc = (mx.maximum(q @ k[:, :, s0:s1].swapaxes(-1, -2), 0) * w).sum(
                axis=1, keepdims=True
            )  # [B, 1, L, blk]
            if mask is not None:
                sc = mx.where(mask[..., s0:s1], sc, -mx.inf)
            ids = mx.broadcast_to(mx.arange(s0, s1, dtype=mx.int32), sc.shape)
            if best_v is not None and best_i is not None:
                sc = mx.concatenate([best_v, sc], axis=-1)
                ids = mx.concatenate([best_i, ids], axis=-1)
            if int(sc.shape[-1]) > top_k:
                pos = mx.argpartition(sc, kth=-top_k, axis=-1)[..., -top_k:]
                sc = mx.take_along_axis(sc, pos, axis=-1)
                ids = mx.take_along_axis(ids, pos, axis=-1)
            best_v, best_i = sc, ids
        assert best_i is not None
        return mx.stop_gradient(best_i)


class KimiK31DSAAttention(kimi_k3.KimiK3MLAAttention):
    """Kimi K3 MLA attention augmented with the K3.1 DSA sparse-attention indexer."""

    def __init__(self, args: kimi_k3.TextArgs, dsa: dict[str, Any]) -> None:
        super().__init__(args)
        self.indexer = KimiK31Indexer(args, dsa)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: KVCache | DSACache | None = None,
    ) -> mx.array:
        b, seq_len, _ = x.shape
        mla_cache: KVCache | None = None
        idx_cache: KVCache | None = None
        if isinstance(cache, CacheList):
            mla_cache = cast(KVCache, cache[0])
            idx_cache = cast(KVCache, cache[1])
        elif cache is not None:
            mla_cache = cache

        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr)
        q = q.reshape(b, seq_len, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(b, seq_len, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = mx.expand_dims(self.kv_a_layernorm(compressed_kv), axis=1)
        if mla_cache is not None:
            kv_latent, k_pe = mla_cache.update_and_fetch(kv_latent, k_pe)

        topk = self.indexer(x, qr, mask, idx_cache)
        if topk is not None:
            n_keys = int(kv_latent.shape[2])
            sel = mx.put_along_axis(
                mx.zeros((b, 1, seq_len, n_keys), dtype=mx.bool_),
                topk,
                mx.array(True),
                axis=-1,
            )
            mask = sel if mask is None else mx.logical_and(mask, sel)

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )
        if seq_len == 1:
            q_nope = self.embed_q(q_nope)
            k = v = kv_latent
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)
        output = scaled_dot_product_attention(
            q_nope, k, v, cache=mla_cache, scale=self.scale, mask=pe_scores
        )
        if seq_len == 1:
            output = self.unembed_out(output)
        output = output.transpose(0, 2, 1, 3).reshape(b, seq_len, -1)
        if self.use_gate:
            output = output * mx.sigmoid(self.g_proj(x))
        return self.o_proj(output)


@dataclass
class PipelineStage:
    """Where a rank sits in an EXO pipeline: arbitrary ``[start, end)`` layer range and
    its neighbours (rank 0 holds the first layers, ``last_rank`` holds the final ones)."""

    group: mx.distributed.Group
    start: int
    end: int
    previous_rank: int | None
    next_rank: int | None
    last_rank: int
    in_blocks: int = 0


class _StageTimer:
    """Wall time of one forward on this rank, split at the pipeline's sync points."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.last = self.start
        self.parts: dict[str, float] = {}

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.parts[name] = self.parts.get(name, 0.0) + now - self.last
        self.last = now


@dataclass
class _TimingStats:
    steps: int = 0
    sums: dict[str, float] = field(default_factory=dict[str, float])
    last_end: float | None = None
    decode_calls: int = 0
    detail_steps: int = 0
    detail_sums: dict[str, float] = field(default_factory=dict[str, float])
    detail_layers: dict[str, int] = field(default_factory=dict[str, int])
    bench_done: bool = False


_TIMING_STATS = _TimingStats()
_TIMING_ORDER = ("recv", "build", "compute", "send", "gather", "between", "step")


def _format_parts(parts: dict[str, float], scale: float) -> str:
    return ", ".join(
        f"{name} {parts[name] * scale * 1000:.1f}ms"
        for name in _TIMING_ORDER
        if name in parts
    )


def _report_timing(
    timer: _StageTimer,
    stage: PipelineStage,
    seq_len: int,
    num_layers: int,
    detailed: bool = False,
) -> None:
    stats = _TIMING_STATS
    rank = stage.group.rank()
    parts = dict(timer.parts)
    parts["step"] = timer.last - timer.start
    if seq_len > 1:
        stats.last_end = None
        logger.info(
            f"kimi timing rank {rank} layers [{stage.start},{stage.end}) prefill "
            f"{seq_len} tokens: {_format_parts(parts, 1.0)}"
        )
        return
    if detailed:
        # A step split into parts is slower: keep it out of the decode averages
        stats.last_end = None
        return
    if stats.last_end is not None:
        parts["between"] = timer.start - stats.last_end
    stats.last_end = timer.last
    for name, value in parts.items():
        stats.sums[name] = stats.sums.get(name, 0.0) + value
    stats.steps += 1
    if stats.steps < TIMING_EVERY:
        return
    scale = 1.0 / stats.steps
    per_layer = stats.sums.get("compute", 0.0) * scale * 1000 / max(num_layers, 1)
    full = (stats.sums["step"] + stats.sums.get("between", 0.0)) * scale
    logger.info(
        f"kimi timing rank {rank} layers [{stage.start},{stage.end}) decode avg of "
        f"{stats.steps}: {_format_parts(stats.sums, scale)}; compute per layer "
        f"{per_layer:.2f}ms; {1 / full:.2f} tok/s"
    )
    stats.steps = 0
    stats.sums = {}


def _next_step_detailed() -> bool:
    stats = _TIMING_STATS
    stats.decode_calls += 1
    return stats.decode_calls % TIMING_LAYERS_EVERY == 0


def _timed(acc: dict[str, float], name: str, fn: Any, *args: Any) -> Any:
    """Run ``fn`` and evaluate its result, adding the wall time to ``acc[name]``.
    The inputs must already be evaluated."""
    start = time.perf_counter()
    out = fn(*args)
    mx.eval(out)
    acc[name] = acc.get(name, 0.0) + time.perf_counter() - start
    return out


def _attn_kind(layer: Any) -> str:
    if layer.is_linear:
        return "attn_kda"
    if isinstance(layer.self_attn, KimiK31DSAAttention):
        return "attn_dsa"
    return "attn_mla"


def _mlp_detailed(mlp: Any, x: mx.array, acc: dict[str, float]) -> mx.array:
    """``KimiK3SparseMoE.__call__`` (no sharding group) with each part timed."""
    if not isinstance(mlp, kimi_k3.KimiK3SparseMoE):
        return _timed(acc, "dense_mlp", mlp, x)
    args = mlp.args
    scores = _timed(acc, "moe_gate", mlp.gate, x)
    inds, weights = _timed(
        acc,
        "moe_select",
        kimi_k3._group_expert_select,  # pyright: ignore[reportPrivateUsage]
        scores,
        mlp.e_score_correction_bias,
        args.num_experts_per_token,
        args.num_expert_group,
        args.topk_group,
        args.routed_scaling_factor,
        args.moe_renormalize,
    )
    y = x
    if mlp.latent_size is not None:
        y = _timed(acc, "moe_latent_down", mlp.routed_expert_down_proj, x)
    y = _timed(acc, "moe_experts", mlp.switch_mlp, y, inds)
    routed = y
    y = _timed(
        acc, "moe_combine", lambda: (routed * weights[..., None]).sum(axis=-2)
    )
    shared = (
        _timed(acc, "moe_shared", mlp.shared_experts, x)
        if mlp.shared_experts is not None
        else None
    )
    if mlp.latent_size is not None:
        latent = y
        norm = mlp.routed_expert_norm
        up = mlp.routed_expert_up_proj
        y = _timed(
            acc,
            "moe_latent_up",
            lambda: up(norm(latent) if norm is not None else latent),
        )
    if shared is not None:
        y = y + shared
    return y


def _layer_detailed(
    layer: Any,
    x: mx.array,
    mask: mx.array | None,
    cache: Any,
    blocks: Any,
    acc: dict[str, float],
) -> tuple[mx.array, Any]:
    """``KimiK3DecoderLayer.__call__`` (inference) with each part timed."""
    attn = _attn_kind(layer)
    mx.eval(x)
    if not layer.use_attn_res:
        normed = _timed(acc, "norm", layer.input_layernorm, x)
        h = x + _timed(acc, attn, layer.self_attn, normed, mask, cache)
        normed = _timed(acc, "norm", layer.post_attention_layernorm, h)
        return h + _mlp_detailed(layer.mlp, normed, acc), blocks

    if layer._attn_res_w_eff is None:
        layer._attn_res_w_eff = layer.self_attention_res_norm.weight.astype(
            mx.float32
        ) * layer.self_attention_res_proj.weight.reshape(-1)
        layer._mlp_res_w_eff = layer.mlp_res_norm.weight.astype(
            mx.float32
        ) * layer.mlp_res_proj.weight.reshape(-1)

    mix = kimi_k3._attn_res_mix  # pyright: ignore[reportPrivateUsage]
    partial_sum: mx.array | None = x
    h = _timed(acc, "res_mix", mix, blocks, x, layer._attn_res_w_eff, layer.eps, True)
    if layer.is_block_start:
        blocks.append(x)
        partial_sum = None
    normed = _timed(acc, "norm", layer.input_layernorm, h)
    y = _timed(acc, attn, layer.self_attn, normed, mask, cache)
    partial_sum = y if partial_sum is None else partial_sum + y
    mx.eval(partial_sum)
    if blocks.raw is not None:
        mx.eval(blocks.raw, blocks.inv_rms)
    h = _timed(
        acc, "res_mix", mix, blocks, partial_sum, layer._mlp_res_w_eff, layer.eps, True
    )
    normed = _timed(acc, "norm", layer.post_attention_layernorm, h)
    return partial_sum + _mlp_detailed(layer.mlp, normed, acc), blocks


def _report_layers(
    stage: PipelineStage, acc: dict[str, float], kinds: dict[str, int]
) -> None:
    stats = _TIMING_STATS
    for name, value in acc.items():
        stats.detail_sums[name] = stats.detail_sums.get(name, 0.0) + value
    stats.detail_layers = kinds
    stats.detail_steps += 1
    if stats.detail_steps < TIMING_LAYERS_REPORT:
        return
    scale = 1000.0 / stats.detail_steps
    total = sum(stats.detail_sums.values()) * scale
    parts = ", ".join(
        f"{name} {value * scale:.1f}ms"
        for name, value in sorted(
            stats.detail_sums.items(), key=lambda item: -item[1]
        )
    )
    per_kind = ", ".join(
        f"{kind} {stats.detail_sums.get(kind, 0.0) * scale / count:.2f}ms/layer x{count}"
        for kind, count in sorted(kinds.items())
    )
    logger.info(
        f"kimi layers rank {stage.group.rank()} layers [{stage.start},{stage.end}) "
        f"split decode step avg of {stats.detail_steps}: total {total:.1f}ms; "
        f"{parts}; {per_kind}"
    )
    stats.detail_steps = 0
    stats.detail_sums = {}


def _module_bytes(*modules: Any) -> int:
    return sum(
        cast(mx.array, v).nbytes
        for module in modules
        for _, v in tree_flatten(module.parameters())
    )


def _bench(
    results: list[tuple[str, float, int]], name: str, fn: Any, nbytes: int = 0
) -> None:
    """Average wall time of ``fn`` over ``BENCH_REPS`` lazy calls evaluated at once."""
    for _ in range(3):
        mx.eval(fn())
    start = time.perf_counter()
    outs = [fn() for _ in range(BENCH_REPS)]
    mx.eval(outs)
    ms = (time.perf_counter() - start) * 1000 / BENCH_REPS
    results.append((name, ms, nbytes))


def _bench_kda(
    results: list[tuple[str, float, int]], layer: Any, x: mx.array
) -> None:
    a = layer.self_attn
    heads, dim, proj = a.num_heads, a.head_dim, a.projection_dim
    dtype = x.dtype
    _bench(results, "kda.qkv_proj", lambda: a.qkv_proj(x), _module_bytes(a.qkv_proj))
    if a.use_full_rank_gate:
        _bench(results, "kda.g_proj", lambda: a.g_proj(x), _module_bytes(a.g_proj))
    else:
        _bench(
            results,
            "kda.g_ab_proj",
            lambda: a.g_b_proj(a.g_a_proj(x)),
            _module_bytes(a.g_a_proj, a.g_b_proj),
        )
    _bench(
        results,
        "kda.f_ab_b_proj",
        lambda: (a.f_b_proj(a.f_a_proj(x)), a.b_proj(x)),
        _module_bytes(a.f_a_proj, a.f_b_proj, a.b_proj),
    )
    o_in = mx.random.normal((1, 1, proj)).astype(dtype)
    gate = mx.random.normal((1, 1, heads, dim)).astype(dtype)
    conv_state = mx.zeros((1, a.conv_kernel - 1, 3 * proj), dtype=dtype)
    ssm_state = mx.zeros((1, heads, dim, dim), dtype=mx.float32)
    qkv = a.qkv_proj(x)
    mx.eval(o_in, gate, conv_state, ssm_state, qkv)
    _bench(results, "kda.o_proj", lambda: a.o_proj(o_in), _module_bytes(a.o_proj))
    _bench(
        results,
        "kda.qkv_conv",
        lambda: a.qkv_conv(qkv, conv_state, None, None),
        _module_bytes(a.qkv_conv),
    )
    conv_out, _ = a.qkv_conv(qkv, conv_state, None, None)
    q = conv_out[..., :proj].reshape(1, 1, heads, dim)
    k = conv_out[..., proj : 2 * proj].reshape(1, 1, heads, dim)
    v = conv_out[..., 2 * proj :].reshape(1, 1, heads, dim)
    mx.eval(q, k, v)
    _bench(
        results,
        "kda.normalize_qk",
        lambda: normalize_qk(q, k, inv_scale=a.scale, eps=1e-6),
    )
    qn, kn = normalize_qk(q, k, inv_scale=a.scale, eps=1e-6)
    a_logits = a.f_b_proj(a.f_a_proj(x)).reshape(1, 1, heads, dim)
    b_logits = a.b_proj(x).reshape(1, 1, heads)
    a_log = a.A_log.reshape(heads, 1)
    dt_bias = a.dt_bias.reshape(heads, dim)
    mx.eval(qn, kn, a_logits, b_logits, a_log, dt_bias)
    _bench(
        results,
        "kda.gated_delta_update",
        lambda: gated_delta_update(
            qn,
            kn,
            v,
            a_logits,
            b_logits,
            a_log,
            dt_bias,
            state=ssm_state,
            mask=None,
            use_kernel=True,
            lower_bound=a.lower_bound,
        ),
        ssm_state.nbytes * 2,
    )
    _bench(
        results,
        "kda.o_norm_gate",
        lambda: (a.o_norm(v) * mx.sigmoid(gate)).reshape(1, 1, -1),
    )
    step = a._step if a._step is not None else mx.compile(a._decode_core)  # pyright: ignore[reportPrivateUsage]
    _bench(
        results,
        "kda.decode_core_compiled",
        lambda: step(x, conv_state, ssm_state),
        _module_bytes(a),
    )
    _bench(
        results,
        "kda.decode_core_eager",
        lambda: a._decode_core(x, conv_state, ssm_state),  # pyright: ignore[reportPrivateUsage]
        _module_bytes(a),
    )
    _bench(
        results,
        "kda.attn_call",
        lambda: a(x, None, ArraysCache(size=2)),
        _module_bytes(a),
    )
    blocks_eps = layer.eps
    _bench(
        results,
        "kda.layer_call",
        lambda: layer(x, None, ArraysCache(size=2), kimi_k3.ResidualBlocks(blocks_eps))[0],
        _module_bytes(layer),
    )


def _bench_moe(results: list[tuple[str, float, int]], mlp: Any, x: mx.array) -> None:
    args = mlp.args
    num_experts = int(mlp.gate.weight.shape[0])
    top_k = args.num_experts_per_token
    _bench(results, "moe.gate", lambda: mlp.gate(x), _module_bytes(mlp.gate))
    scores = mlp.gate(x)
    mx.eval(scores)

    def select() -> Any:
        return kimi_k3._group_expert_select(  # pyright: ignore[reportPrivateUsage]
            scores,
            mlp.e_score_correction_bias,
            top_k,
            args.num_expert_group,
            args.topk_group,
            args.routed_scaling_factor,
            args.moe_renormalize,
        )

    _bench(results, "moe.select", select)
    inds, _ = select()
    y = x
    if mlp.latent_size is not None:
        _bench(
            results,
            "moe.latent_down",
            lambda: mlp.routed_expert_down_proj(x),
            _module_bytes(mlp.routed_expert_down_proj),
        )
        y = mlp.routed_expert_down_proj(x)
    mx.eval(inds, y)
    expert_bytes = _module_bytes(mlp.switch_mlp) * top_k // max(num_experts, 1)
    random_inds = [
        mx.random.randint(0, num_experts, tuple(inds.shape)).astype(inds.dtype)
        for _ in range(BENCH_REPS + 3)
    ]
    mx.eval(random_inds)
    picks = iter(random_inds)
    _bench(
        results,
        "moe.experts_random",
        lambda: mlp.switch_mlp(y, next(picks)),
        expert_bytes,
    )
    _bench(
        results,
        "moe.experts_same",
        lambda: mlp.switch_mlp(y, inds),
        expert_bytes,
    )
    if mlp.shared_experts is not None:
        _bench(
            results,
            "moe.shared",
            lambda: mlp.shared_experts(x),
            _module_bytes(mlp.shared_experts),
        )
    if mlp.latent_size is not None:
        latent = mx.random.normal((1, 1, mlp.latent_size)).astype(x.dtype)
        mx.eval(latent)
        norm = mlp.routed_expert_norm
        up = mlp.routed_expert_up_proj
        _bench(
            results,
            "moe.latent_up",
            lambda: up(norm(latent) if norm is not None else latent),
            _module_bytes(up),
        )
    _bench(results, "moe.call", lambda: mlp(x))


def _run_bench(
    text_model: kimi_k3.KimiK3TextModel,
    stage: PipelineStage,
    dtype: mx.Dtype,
    layer_caches: list[Any],
    ssm_mask: mx.array | None,
) -> None:
    """One-off decode microbenchmark of this rank's first KDA, attention and MoE layer
    on fresh caches (the real caches are not touched)."""
    rank = stage.group.rank()
    prefix = f"kimi bench rank {rank} layers [{stage.start},{stage.end})"
    layers = [
        text_model.layers[i] for i in range(text_model.start_idx, text_model.end_idx)
    ]
    kda_i = next((i for i, layer in enumerate(layers) if layer.is_linear), None)
    full_i = next((i for i, layer in enumerate(layers) if not layer.is_linear), None)
    if kda_i is not None:
        real_cache = layer_caches[kda_i]
        logger.info(
            f"{prefix} kda fast path check: ssm_mask is None {ssm_mask is None}, "
            f"cache {type(real_cache).__name__}, lengths is None "
            f"{getattr(real_cache, 'lengths', None) is None}, compiled step "
            f"{layers[kda_i].self_attn._step is not None}"  # pyright: ignore[reportPrivateUsage]
        )

    results: list[tuple[str, float, int]] = []
    start = time.perf_counter()
    x = mx.random.normal((1, 1, text_model.args.hidden_size)).astype(dtype)
    ref = mx.ones((256 * 1024 * 1024,), dtype=mx.bfloat16)
    mx.eval(x, ref)
    _bench(results, "ref.read_512MB", lambda: ref.sum(), ref.nbytes)
    _bench(results, "ref.tiny_op", lambda: x + 1)
    if kda_i is not None:
        _bench_kda(results, layers[kda_i], x)
    if full_i is not None:
        layer = layers[full_i]
        attn = layer.self_attn
        kind = _attn_kind(layer)
        make_cache = DSACache if isinstance(attn, KimiK31DSAAttention) else KVCache
        _bench(
            results,
            f"{kind}.attn_call",
            lambda: attn(x, None, make_cache()),
            _module_bytes(attn),
        )
        eps = layer.eps
        _bench(
            results,
            f"{kind}.layer_call",
            lambda: layer(x, None, make_cache(), kimi_k3.ResidualBlocks(eps))[0],
            _module_bytes(layer),
        )
    moe_layer = next(
        (layer for layer in layers if isinstance(layer.mlp, kimi_k3.KimiK3SparseMoE)),
        None,
    )
    if moe_layer is not None:
        _bench_moe(results, moe_layer.mlp, x)

    for name, ms, nbytes in results:
        bandwidth = (
            f" ({nbytes / 1e6:.1f}MB, {nbytes / ms / 1e6:.0f}GB/s)" if nbytes else ""
        )
        logger.info(f"{prefix} {name} {ms * 1000:.0f}us{bandwidth}")
    logger.info(
        f"{prefix} done in {time.perf_counter() - start:.1f}s, {BENCH_REPS} reps each"
    )


def _anchor_cache_dependency(cache_entry: object, dep: mx.array) -> None:
    """Ensure distributed sends evaluate before lazy cache writes are discarded."""
    if cache_entry is None:
        return
    if isinstance(cache_entry, CacheList):
        for i in range(2):
            inner = cast(KVCache, cache_entry[i])
            if inner.keys is not None:
                inner.keys = mx.depends(inner.keys, dep)
    elif isinstance(cache_entry, ArraysCache):
        for i in range(len(cache_entry.cache)):
            item = cache_entry.cache[i]
            if item is not None:
                cache_entry.cache[i] = mx.depends(item, dep)
    elif hasattr(cache_entry, "keys"):
        keys = cast(mx.array | None, getattr(cache_entry, "keys"))  # noqa: B009
        if keys is not None:
            setattr(cache_entry, "keys", mx.depends(keys, dep))  # noqa: B010


def _forward_text_model(
    text_model: kimi_k3.KimiK3TextModel,
    inputs: mx.array,
    cache: list[Any] | None,
    input_embeddings: mx.array | None,
    stage: PipelineStage | None,
) -> mx.array:
    """Run ``KimiK3TextModel`` with ``input_embeddings`` and EXO rank-0-first pipeline
    stages (packing Attention Residuals ``ResidualBlocks`` across arbitrary layer cuts)."""
    timer = _StageTimer() if TIMING and stage is not None else None
    h = (
        input_embeddings
        if input_embeddings is not None
        else text_model.embed_tokens(inputs)
    )
    boundary_dtype = h.dtype
    batch = int(h.shape[0])

    start_idx = text_model.start_idx
    end_idx = text_model.end_idx
    num_layers = end_idx - start_idx
    layer_caches: list[Any] = cache if cache is not None else [None] * num_layers

    ssm_mask = (
        create_ssm_mask(h, layer_caches[text_model.ssm_idx])
        if text_model.ssm_idx is not None
        else None
    )
    attn_mask_raw = (
        create_attention_mask(
            h, layer_caches[text_model.attn_idx], return_array=True
        )
        if text_model.attn_idx is not None
        else None
    )
    attn_mask = attn_mask_raw if isinstance(attn_mask_raw, mx.array) else None

    blocks = (
        kimi_k3.ResidualBlocks(text_model.args.rms_norm_eps)
        if text_model.use_attn_res
        else None
    )

    if (
        BENCH
        and stage is not None
        and int(h.shape[1]) == 1
        and not _TIMING_STATS.bench_done
    ):
        _TIMING_STATS.bench_done = True
        try:
            _run_bench(text_model, stage, boundary_dtype, layer_caches, ssm_mask)
        except Exception:  # noqa: BLE001
            logger.opt(exception=True).warning("kimi bench failed")
        if timer is not None:
            timer = _StageTimer()

    if stage is not None and stage.previous_rank is not None:
        # Materialize before distributed recv so Metal GPU watchdog cannot time out.
        mx.eval(h)
        if blocks is not None:
            template = mx.zeros((stage.in_blocks + 1, *h.shape), boundary_dtype)
            packed = mx.distributed.recv_like(
                template, stage.previous_rank, group=stage.group
            )
            mx.eval(packed)
            h = packed[-1]
            if stage.in_blocks > 0:
                blocks.raw = packed[:-1]
                xf = blocks.raw.astype(mx.float32)
                blocks.inv_rms = mx.rsqrt(
                    (xf * xf).mean(axis=-1) + text_model.args.rms_norm_eps
                )
        else:
            h = mx.distributed.recv_like(h, stage.previous_rank, group=stage.group)
            mx.eval(h)
    if timer is not None:
        timer.mark("recv")

    detailed = (
        timer is not None
        and TIMING_LAYERS
        and int(h.shape[1]) == 1
        and _next_step_detailed()
    )
    detail_acc: dict[str, float] = {}
    detail_kinds: dict[str, int] = {}
    for i in range(num_layers):
        layer = text_model.layers[start_idx + i]
        assert layer is not None
        mask = ssm_mask if layer.is_linear else attn_mask
        if detailed:
            kind = _attn_kind(layer)
            detail_kinds[kind] = detail_kinds.get(kind, 0) + 1
            h, blocks = _layer_detailed(
                layer, h, mask, layer_caches[i], blocks, detail_acc
            )
        else:
            h, blocks = layer(h, mask=mask, cache=layer_caches[i], blocks=blocks)

    if detailed and stage is not None:
        _report_layers(stage, detail_acc, detail_kinds)

    if timer is not None:
        timer.mark("build")
        if blocks is not None and blocks.raw is not None:
            mx.eval(h, blocks.raw)
        else:
            mx.eval(h)
        timer.mark("compute")

    if stage is not None and stage.next_rank is not None:
        if blocks is not None:
            if blocks.raw is None:
                packed = h[None].astype(boundary_dtype)
            else:
                packed = mx.concatenate([blocks.raw, h[None]]).astype(boundary_dtype)
            mx.eval(packed)
            sent = mx.distributed.send(packed, stage.next_rank, group=stage.group)
            mx.eval(sent)
            h = sent[-1]
        else:
            out_h = h.astype(boundary_dtype)
            mx.eval(out_h)
            sent = mx.distributed.send(out_h, stage.next_rank, group=stage.group)
            mx.eval(sent)
            h = sent
        if layer_caches:
            _anchor_cache_dependency(layer_caches[-1], h)
    elif blocks is not None:
        if text_model.training or text_model._output_res_w_eff is None:
            text_model._output_res_w_eff = (
                text_model.output_attn_res_norm.weight.astype(mx.float32)
                * text_model.output_attn_res_proj.weight.reshape(-1)
            )
        h = kimi_k3._attn_res_mix(  # pyright: ignore[reportPrivateUsage]
            blocks,
            h,
            text_model._output_res_w_eff,
            text_model.args.rms_norm_eps,
            not text_model.training,
        )
    if timer is not None:
        timer.mark("send")

    if stage is not None and stage.group.size() > 1:
        out_h = h.astype(boundary_dtype)
        mx.eval(out_h)
        gathered = mx.distributed.all_gather(out_h, group=stage.group)
        mx.eval(gathered)
        h = gathered[stage.last_rank * batch : (stage.last_rank + 1) * batch]
        mx.eval(h)

    if timer is not None and stage is not None:
        timer.mark("gather")
        _report_timing(timer, stage, int(h.shape[1]), num_layers, detailed)

    return text_model.norm(h)


class Model(kimi_k3.Model):
    """Kimi K3.1 Pro language model with DSA sparse-attention layers."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__(args)
        self._stage: PipelineStage | None = None
        dsa = dict(args.dsa_config or {})
        raw_dsa_layers = dsa.get("dsa_layers") or []
        self.dsa_layers: set[int] = {
            int(idx) for idx in cast(list[int], raw_dsa_layers)
        }
        if self.dsa_layers:
            targs = self.language_model.args
            for i, layer in enumerate(self.language_model.model.layers):
                if layer is not None and (i + 1) in self.dsa_layers and not layer.is_linear:
                    layer.self_attn = KimiK31DSAAttention(targs, dsa)

    def set_pipeline_stage(self, stage: PipelineStage) -> None:
        """Keep only ``[stage.start, stage.end)`` layers while preserving indices."""
        text_model = self.language_model.model
        text_model.pipeline_rank = stage.group.rank()
        text_model.pipeline_size = stage.group.size()
        text_model.start_idx = stage.start
        text_model.end_idx = stage.end
        text_model.num_layers = stage.end - stage.start
        text_model.layers = [
            layer if stage.start <= i < stage.end else None
            for i, layer in enumerate(text_model.layers)
        ]
        if text_model.use_attn_res:
            block_size = text_model.args.attn_res_block_size
            assert block_size is not None and block_size > 0
            stage.in_blocks = (
                (stage.start + block_size - 1) // block_size if stage.start > 0 else 0
            )
            text_model.in_blocks = stage.in_blocks
        else:
            stage.in_blocks = 0
            text_model.in_blocks = 0
        text_model._set_cache_indices()  # pyright: ignore[reportPrivateUsage]
        self._stage = stage

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        out = _forward_text_model(
            self.language_model.model,
            inputs,
            cache,
            input_embeddings,
            self._stage,
        )
        if self.language_model.lm_head is None:
            return self.language_model.model.embed_tokens.as_linear(out)
        return self.language_model.lm_head(out)

    def make_cache(self) -> list[ArraysCache | KVCache | DSACache]:
        caches: list[ArraysCache | KVCache | DSACache] = []
        for layer in self.layers:
            if layer.is_linear:
                caches.append(ArraysCache(size=2))
            elif isinstance(layer.self_attn, KimiK31DSAAttention):
                caches.append(DSACache())
            else:
                caches.append(KVCache())
        return caches
