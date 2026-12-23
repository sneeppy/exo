"""Tensor parallelism with unequal shares: a tiny Kimi K3.1 split 3:2:1 between three ranks
(MLX's ring backend on localhost) against a single device, and the slicing it is built on.

The routed experts' outputs go through a norm after they are summed, so a rank's outputs
can't be checked one by one: the ranks have to run together.
"""

import json
import multiprocessing as mp
import os
import tempfile
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.kimi_k3 import KimiK3DeltaAttention
from mlx_lm.models.switch_layers import SwitchLinear

from exo.download import slices
from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.auto_parallel import tensor_auto_parallel
from exo.worker.engines.mlx.models.kimi_k31.model import Model, ModelArgs
from exo.worker.engines.mlx.models.kimi_k31.sharding import (
    _slice_layer,  # pyright: ignore[reportPrivateUsage]
)
from exo.worker.engines.mlx.sharding.uneven import slice_in, slice_out, unit_range
from exo.worker.engines.mlx.utils_mlx import load_model_checked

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


def _weights(model: nn.Module) -> dict[str, mx.array]:
    return dict(cast(list[tuple[str, mx.array]], tree_flatten(model.parameters())))


def _save(model: Model, mode: str | None, directory: Path) -> list[str]:
    """Write the model as a checkpoint of several files; their names."""
    weights = _weights(model)
    names = [f"model-0000{i + 1}-of-00003.safetensors" for i in range(3)]
    weight_map = {key: names[i % 3] for i, key in enumerate(weights)}
    for name in names:
        mx.save_safetensors(  # pyright: ignore[reportUnknownMemberType]
            str(directory / name),
            {key: weights[key] for key, file in weight_map.items() if file == name},
            {"format": "mlx"},
        )
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    config = dict(_CONFIG)
    if mode == "experts":
        config["quantization"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    (directory / "config.json").write_text(json.dumps(config))
    return names


def _cut(source: Path, names: list[str], rank: int, target: Path) -> None:
    """What a node keeps of the checkpoint: its part of every file, and the configs."""
    part = slices.layout("kimi_k31", _UNITS, rank)
    assert part is not None
    target.mkdir(parents=True)
    for name in names:
        cutting = slices.plan_cutting(source / name, part)
        data = b"".join(slices.cut_blocks(source / name, cutting))
        assert len(data) == cutting.size
        (target / name).write_bytes(data)
    for name in ("model.safetensors.index.json", "config.json"):
        (target / name).write_bytes((source / name).read_bytes())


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
    parts: str | None,
) -> None:
    os.environ["MLX_HOSTFILE"] = hostfile_path
    os.environ["MLX_RANK"] = str(rank)
    try:
        group = mx.distributed.init(backend="ring", strict=True)
        if parts is None:
            loader = tensor_auto_parallel(_model(mode), group, _UNITS)
        else:
            sliced = load_model_checked(Path(parts) / slices.SLICES_DIR / f"rank{rank}")
            loader = tensor_auto_parallel(sliced, group, _UNITS, presliced=True)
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


def _sharded_logits(
    mode: str | None, base_port: int, parts: Path | None = None
) -> list[list[float]]:
    context = mp.get_context("spawn")
    ranks = range(len(_UNITS))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([f"127.0.0.1:{base_port + rank}" for rank in ranks], f)
        hostfile_path = f.name
    try:
        result_queue: Any = context.Queue()
        processes = [
            context.Process(
                target=_run_rank,
                args=(
                    mode,
                    rank,
                    hostfile_path,
                    result_queue,
                    None if parts is None else str(parts),
                ),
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


@pytest.mark.parametrize("mode", [None, "experts"])
def test_parts_cut_from_the_files_are_those_cut_from_the_model(
    mode: str | None, tmp_path: Path
) -> None:
    names = _save(_model(mode), mode, tmp_path)
    for rank in range(len(_UNITS)):
        part = tmp_path / f"rank{rank}"
        _cut(tmp_path, names, rank, part)
        model = _model(mode)
        for layer in model.layers:
            _slice_layer(layer, _UNITS, rank)
        expected = _weights(model)
        found: dict[str, mx.array] = {}
        for name in names:
            found |= cast(dict[str, mx.array], mx.load(str(part / name)))
        assert found.keys() == expected.keys()
        for key, value in expected.items():
            assert found[key].dtype == value.dtype, key
            assert found[key].shape == value.shape, key
            assert mx.array_equal(found[key], value).item(), key


@pytest.mark.parametrize("mode,base_port", [(None, 29742), ("experts", 29746)])
def test_a_model_loaded_from_parts_matches_a_single_device(
    mode: str | None, base_port: int, tmp_path: Path
) -> None:
    names = _save(_model(mode), mode, tmp_path)
    for rank in range(len(_UNITS)):
        _cut(tmp_path, names, rank, tmp_path / slices.SLICES_DIR / f"rank{rank}")
    single = np.array(_generate(_model(mode)))
    sharded = np.array(_sharded_logits(mode, base_port, tmp_path))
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
