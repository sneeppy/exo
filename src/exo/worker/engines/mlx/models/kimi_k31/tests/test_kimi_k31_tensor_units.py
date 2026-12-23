"""Tensor parallelism with unequal shares: a tiny Kimi K3.1 split 3:2:1 between three ranks
(MLX's ring backend on localhost) against a single device, and the slicing it is built on.

The routed experts' outputs go through a norm after they are summed, so a rank's outputs
can't be checked one by one: the ranks have to run together.
"""

import json
import multiprocessing as mp
import os
import tempfile
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.kimi_k3 import KimiK3DeltaAttention
from mlx_lm.models.switch_layers import SwitchLinear

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.auto_parallel import tensor_auto_parallel
from exo.worker.engines.mlx.models.kimi_k31.model import Model, ModelArgs
from exo.worker.engines.mlx.sharding.uneven import slice_in, slice_out, unit_range

_UNITS = [3, 2, 1]
_HEAD_DIM = 32
_PROMPT = [[(7 * i + 3) % 64 for i in range(11)]]
_DECODE_STEPS = 4

# Every split dimension is 6 units of whole quantization groups (32)
_CONFIG: dict[str, Any] = {
    "model_type": "kimi_k31",
    "text_config": {
        "model_type": "kimi_linear",
        "vocab_size": 64,
        "hidden_size": 64,
        "num_hidden_layers": 6,
        "num_attention_heads": 6,
        "num_key_value_heads": 6,
        "intermediate_size": 384,
        "rms_norm_eps": 1e-6,
        "attn_res_block_size": 2,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "num_experts": 4,
        "num_experts_per_token": 2,
        "num_shared_experts": 2,
        "moe_intermediate_size": 192,
        "routed_expert_hidden_size": 64,
        "latent_moe_use_norm": True,
        "first_k_dense_replace": 1,
        "linear_attn_config": {
            "kda_layers": [1, 2, 4, 5],
            "num_heads": 6,
            "head_dim": _HEAD_DIM,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "use_full_rank_gate": True,
        },
        "dsa_config": {
            "dsa_layers": [3, 6],
            "index_topk": 4,
            "index_head_dim": 32,
            "index_num_heads": 2,
        },
    },
}


def _model(mode: str | None) -> Model:
    mx.random.seed(0)
    model = Model(ModelArgs.from_dict(_CONFIG))
    for layer in model.layers:
        attn = layer.self_attn
        if isinstance(attn, KimiK3DeltaAttention):
            # Zero in a new model, which would hide a rank with another rank's part
            attn.dt_bias = mx.random.normal(attn.dt_bias.shape)
    if mode == "experts":
        # As in K3.1 Pro's checkpoint: only the routed experts are quantized
        nn.quantize(
            model,
            group_size=32,
            bits=4,
            mode="mxfp4",
            class_predicate=lambda _path, module: isinstance(module, SwitchLinear),
        )
    elif mode == "all":
        nn.quantize(model, group_size=32, bits=4, class_predicate=model.quant_predicate)
    mx.eval(model.parameters())
    return model


def _generate(model: nn.Module) -> list[list[float]]:
    """Logits of the last prompt position and of each greedy decode step."""
    cache = cast(Model, model).make_cache()
    logits = cast(Model, model)(mx.array(_PROMPT), cache=cache)[:, -1, :]
    steps = [logits]
    for _ in range(_DECODE_STEPS):
        next_id = mx.argmax(logits, axis=-1, keepdims=True)
        logits = cast(Model, model)(next_id, cache=cache)[:, -1, :]
        steps.append(logits)
    mx.eval(*steps)
    return [cast(list[float], step[0].astype(mx.float32).tolist()) for step in steps]


def _run_rank(
    mode: str | None,
    rank: int,
    hostfile_path: str,
    result_queue: Any,  # pyright: ignore[reportAny]
) -> None:
    os.environ["MLX_HOSTFILE"] = hostfile_path
    os.environ["MLX_RANK"] = str(rank)
    try:
        group = mx.distributed.init(backend="ring", strict=True)
        loader = tensor_auto_parallel(_model(mode), group, _UNITS)
        while True:
            try:
                assert isinstance(next(loader), ModelLoadingResponse)
            except StopIteration as stop:
                model = cast(Model, stop.value)
                break
        heads = [layer.self_attn.num_heads for layer in model.layers]
        assert heads == [_UNITS[rank]] * len(heads)
        result_queue.put((rank, True, _generate(model)))  # pyright: ignore[reportAny]
    except Exception as error:
        result_queue.put((rank, False, repr(error)))  # pyright: ignore[reportAny]


def _sharded_logits(mode: str | None, base_port: int) -> list[list[float]]:
    context = mp.get_context("spawn")
    ranks = range(len(_UNITS))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([f"127.0.0.1:{base_port + rank}" for rank in ranks], f)
        hostfile_path = f.name
    try:
        result_queue: Any = context.Queue()
        processes = [
            context.Process(
                target=_run_rank, args=(mode, rank, hostfile_path, result_queue)
            )
            for rank in ranks
        ]
        for process in processes:
            process.start()
        results: dict[int, tuple[bool, object]] = {}
        for _ in processes:
            rank, ok, value = cast(
                tuple[int, bool, object],
                result_queue.get(timeout=120),  # pyright: ignore[reportAny]
            )
            results[rank] = (ok, value)
        for process in processes:
            process.join(timeout=30)
        assert all(ok for ok, _ in results.values()), results
        # Every rank ends with the full logits
        assert all(value == results[0][1] for _, value in results.values())
        return cast(list[list[float]], results[0][1])
    finally:
        os.unlink(hostfile_path)


@pytest.mark.parametrize(
    "mode,base_port", [(None, 29730), ("experts", 29734), ("all", 29738)]
)
def test_an_uneven_split_matches_a_single_device(
    mode: str | None, base_port: int
) -> None:
    single = np.array(_generate(_model(mode)))
    sharded = np.array(_sharded_logits(mode, base_port))
    np.testing.assert_allclose(sharded, single, rtol=1e-3, atol=1e-3)
    assert np.array_equal(sharded.argmax(axis=-1), single.argmax(axis=-1))


def test_unit_ranges_cover_the_dimension_in_rank_order() -> None:
    assert [unit_range(_UNITS, rank, 192) for rank in range(3)] == [
        (0, 96),
        (96, 160),
        (160, 192),
    ]
    with pytest.raises(ValueError, match="doesn't divide"):
        unit_range(_UNITS, 0, 100)


def _linear(quantized: bool, inputs: int, outputs: int) -> nn.Linear:
    mx.random.seed(1)
    layer = nn.Linear(inputs, outputs, bias=False)
    if quantized:
        return cast(nn.Linear, nn.QuantizedLinear.from_linear(layer, 32, 4))
    return layer


@pytest.mark.parametrize("quantized", [False, True])
def test_sliced_outputs_join_and_sliced_inputs_sum_to_the_whole(
    quantized: bool,
) -> None:
    x = mx.random.normal((2, 192))
    whole = _linear(quantized, 192, 192)(x)

    outputs: list[mx.array] = []
    partial: list[mx.array] = []
    for rank in range(3):
        rows = _linear(quantized, 192, 192)
        slice_out(rows, _UNITS, rank)
        outputs.append(rows(x))
        columns = _linear(quantized, 192, 192)
        slice_in(columns, _UNITS, rank)
        start, end = unit_range(_UNITS, rank, 192)
        partial.append(columns(x[:, start:end]))

    assert mx.allclose(mx.concatenate(outputs, axis=-1), whole, atol=1e-5).item()
    assert mx.allclose(partial[0] + partial[1] + partial[2], whole, atol=1e-5).item()


def test_a_fused_projection_is_sliced_in_each_segment() -> None:
    x = mx.random.normal((2, 64))
    q, k, v = mx.split(_linear(False, 64, 3 * 12)(x), 3, axis=-1)

    layer = _linear(False, 64, 3 * 12)
    slice_out(layer, _UNITS, 1, segments=3)

    own = mx.concatenate([part[:, 6:10] for part in (q, k, v)], axis=-1)
    assert mx.allclose(layer(x), own, atol=1e-5).item()


def test_inputs_are_not_sliced_inside_a_quantization_group() -> None:
    # 96 inputs in 6 units are 16 each, half a group
    with pytest.raises(ValueError, match="quantization groups"):
        slice_in(_linear(True, 96, 64), _UNITS, 1)


def test_inputs_of_a_layer_with_a_bias_are_not_sliced() -> None:
    with pytest.raises(ValueError, match="bias"):
        slice_in(nn.Linear(192, 64, bias=True), _UNITS, 0)
