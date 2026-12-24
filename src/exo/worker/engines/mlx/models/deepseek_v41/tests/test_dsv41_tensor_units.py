"""Tensor parallelism with unequal shares: a tiny DeepSeek V4.1 split 3:2:1 between three
ranks (MLX's ring backend on localhost), and evenly between two, against a single device.

The experts' outputs are only whole after they are summed over the ranks, so the ranks have
to run together.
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

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.auto_parallel import tensor_auto_parallel
from exo.worker.engines.mlx.models.deepseek_v41.model import Model
from exo.worker.engines.mlx.models.deepseek_v41.tests.test_dsv41_model import (
    _tiny_model,  # pyright: ignore[reportPrivateUsage]
)

_PROMPT = [[(7 * i + 3) % 64 for i in range(23)]]
_DECODE_STEPS = 4
# As the released checkpoint: FP8 dense weights and FP4 experts
_FP8 = ("q_a_proj", "q_b_proj", "kv_proj", "o_a_proj", "o_b_proj")


def _quantization(path: str, _module: nn.Module) -> bool | dict[str, object]:
    if "switch_mlp" in path:
        return {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    if "shared_experts" in path and path.endswith("_proj"):
        return {"bits": 8, "group_size": 32, "mode": "mxfp8"}
    if path.endswith(_FP8):
        return {"bits": 8, "group_size": 32, "mode": "mxfp8"}
    return False


def _model(quantized: bool) -> Model:
    # Six heads, output groups and units of 32 expert rows: divisible into 3 + 2 + 1
    model = _tiny_model(
        num_attention_heads=6,
        o_groups=6,
        o_lora_rank=32,
        moe_intermediate_size=192,
    )
    if quantized:
        nn.quantize(model, class_predicate=_quantization)
        mx.eval(model.parameters())
    return model


def _generate(model: Model) -> list[list[float]]:
    """Logits of the last prompt position and of each greedy decode step."""
    cache = model.make_cache()
    logits = model(mx.array(_PROMPT), cache=cache)[:, -1, :]
    steps = [logits]
    for _ in range(_DECODE_STEPS):
        next_id = mx.argmax(logits, axis=-1, keepdims=True)
        logits = model(next_id, cache=cache)[:, -1, :]
        steps.append(logits)
    mx.eval(*steps)
    return [cast(list[float], step[0].astype(mx.float32).tolist()) for step in steps]


def _run_rank(
    quantized: bool,
    units: list[int] | None,
    rank: int,
    hostfile_path: str,
    result_queue: Any,  # pyright: ignore[reportAny]
) -> None:
    os.environ["MLX_HOSTFILE"] = hostfile_path
    os.environ["MLX_RANK"] = str(rank)
    try:
        group = mx.distributed.init(backend="ring", strict=True)
        loader = tensor_auto_parallel(_model(quantized), group, units)
        while True:
            try:
                assert isinstance(next(loader), ModelLoadingResponse)
            except StopIteration as stop:
                model = cast(Model, stop.value)
                break
        expected = 3 if units is None else units[rank]
        assert [layer.self_attn.num_heads for layer in model.layers] == [expected] * 6
        result_queue.put((rank, True, _generate(model)))  # pyright: ignore[reportAny]
    except Exception as error:
        result_queue.put((rank, False, repr(error)))  # pyright: ignore[reportAny]


def _sharded_logits(
    quantized: bool, units: list[int] | None, base_port: int
) -> list[list[float]]:
    context = mp.get_context("spawn")
    ranks = range(2 if units is None else len(units))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([f"127.0.0.1:{base_port + rank}" for rank in ranks], f)
        hostfile_path = f.name
    try:
        result_queue: Any = context.Queue()
        processes = [
            context.Process(
                target=_run_rank,
                args=(quantized, units, rank, hostfile_path, result_queue),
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
    "quantized,units,base_port",
    [
        (False, [3, 2, 1], 29750),
        (True, [3, 2, 1], 29754),
        (True, None, 29758),
    ],
)
def test_a_split_matches_a_single_device(
    quantized: bool, units: list[int] | None, base_port: int
) -> None:
    single = np.array(_generate(_model(quantized)))
    sharded = np.array(_sharded_logits(quantized, units, base_port))
    np.testing.assert_allclose(sharded, single, rtol=1e-3, atol=2e-3)
    assert np.array_equal(sharded.argmax(axis=-1), single.argmax(axis=-1))
