"""Tensor parallelism with unequal shares: a tiny DeepSeek V4.1 split 3:2:1 between three
ranks (MLX's ring backend on localhost), and evenly between two, against a single device. And
the same from checkpoint files laid out as DeepSeek publishes them, each rank loading only its
part (slicing.py).

The experts' outputs are only whole after they are summed over the ranks, so the ranks have
to run together.
"""

import json
import multiprocessing as mp
import os
import re
import struct
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from exo.download import slices
from exo.download.hub import RepoFile
from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.auto_parallel import tensor_auto_parallel
from exo.worker.engines.mlx.models.deepseek_v41.model import (
    _RENAMES,  # pyright: ignore[reportPrivateUsage]
    EngramLayout,
    Model,
    NgramHasher,
    _rename,  # pyright: ignore[reportPrivateUsage]
)
from exo.worker.engines.mlx.models.deepseek_v41.tests.test_dsv41_model import (
    _tiny_model,  # pyright: ignore[reportPrivateUsage]
)
from exo.worker.engines.mlx.utils_mlx import load_model_checked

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


# --- a checkpoint as DeepSeek publishes it ---------------------------------------------

_FP8_WEIGHT = re.compile(
    r"\.(?:self_attn\.(?:q_a_proj|q_b_proj|kv_proj|o_a_proj|o_b_proj)"
    r"|shared_experts\.\w+_proj|indexer\.q_b_proj|engram\.wkv)\.weight$"
)
_EXPERT_WEIGHT = re.compile(
    r"model\.layers\.(\d+)\.mlp\.experts\.switch_mlp\.(\w+_proj)\.weight"
)
_W = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}


def _official(name: str) -> str:
    """The checkpoint's name for one of the model's parameters."""
    if name == "lm_head.weight":
        return "head.weight"
    if name == "model.embed_tokens.weight":
        return "embed.weight"
    official = name.removeprefix("model.")
    for theirs, ours in reversed(_RENAMES):
        official = official.replace(ours, theirs)
    assert _rename(official) == name or ".engram.embed." in name, (name, official)
    return official


def _fp8(rows: int, columns: int) -> tuple[mx.array, mx.array]:
    """E4M3 codes of both signs, and one E8M0 scale per 32x32 tile"""
    codes = mx.random.randint(0, 0x78, (rows, columns))
    signs = mx.random.randint(0, 2, (rows, columns)) * 128
    scale = mx.random.randint(112, 116, (rows // 32, columns // 32))
    return (codes + signs).astype(mx.uint8), scale.astype(mx.uint8)


def _fp4(rows: int, columns: int) -> tuple[mx.array, mx.array]:
    """Two E2M1 values a byte, and one E8M0 scale per row of 32"""
    packed = mx.random.randint(-128, 128, (rows, columns // 2))
    scale = mx.random.randint(120, 123, (rows, columns // 32))
    return packed.astype(mx.int8), scale.astype(mx.uint8)


def _as_published(path: Path) -> None:
    """Give the FP8 weights and the scales the types the released files declare, which MLX
    reads as uint8 and writes back as U8."""
    data = path.read_bytes()
    (length,) = cast(tuple[int], struct.unpack("<Q", data[:8]))
    header = cast(dict[str, dict[str, object]], json.loads(data[8 : 8 + length]))
    for name, tensor in header.items():
        if name != "__metadata__" and tensor["dtype"] == "U8":
            tensor["dtype"] = "F8_E8M0" if name.endswith(".scale") else "F8_E4M3"
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data[8 + length :])


def _checkpoint(directory: Path) -> list[str]:
    """Write a random model as DeepSeek lays one out: a file per layer, one for each engram,
    one for the rest. The names of the files."""
    model = _model(False)
    files: dict[str, dict[str, mx.array]] = {}
    mx.random.seed(1)

    def add(name: str, value: mx.array) -> None:
        layer = re.match(r"layers\.(\d+)\.(engram\.)?", name)
        if layer is None:
            file = "model-globals.safetensors"
        else:
            part = "engram" if layer.group(2) else "layer"
            file = f"model-{part}-{layer.group(1)}.safetensors"
        files.setdefault(file, {})[name] = value

    parameters = cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
    for name, value in parameters:
        expert = _EXPERT_WEIGHT.fullmatch(name)
        if expert is not None:
            layer, projection = expert.groups()
            for index in range(value.shape[0]):
                prefix = f"layers.{layer}.ffn.experts.{index}.{_W[projection]}"
                weight, scale = _fp4(value.shape[1], value.shape[2])
                add(f"{prefix}.weight", weight)
                add(f"{prefix}.scale", scale)
        elif _FP8_WEIGHT.search(name):
            official = _official(name)
            # o_a_proj is [groups, rank, in] here, and block diagonal rows in the file
            weight, scale = _fp8(value.size // value.shape[-1], value.shape[-1])
            add(official, weight)
            add(f"{official.removesuffix('weight')}scale", scale)
        else:
            add(_official(name), value)

    weight_map: dict[str, str] = {}
    for file, tensors in files.items():
        mx.save_safetensors(  # pyright: ignore[reportUnknownMemberType]
            str(directory / file), tensors
        )
        _as_published(directory / file)
        weight_map |= dict.fromkeys(tensors, file)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    config = asdict(model.args) | {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [32, 32],
        },
    }
    (directory / "config.json").write_text(json.dumps(config))
    return sorted(files)


def _cut(source: Path, names: list[str], units: list[int], rank: int) -> None:
    """What a node keeps of the checkpoint: its part of the split files, links to the files
    read at run time, and the configs."""
    part = slices.layout("deepseek_v41", units, rank)
    assert part is not None
    files = [
        RepoFile(path=name, size=(source / name).stat().st_size)
        for name in [*names, "model.safetensors.index.json", "config.json"]
    ]
    split = slices.split_files(source, files, part.table)
    shared = slices.shared_files(source, files, part.table)
    assert split is not None
    assert [f.path for f in shared] == [
        "model-engram-1.safetensors",
        "model-engram-3.safetensors",
    ]
    target = source / slices.SLICES_DIR / f"rank{rank}"
    target.mkdir(parents=True)
    for file in split:
        cutting = slices.plan_cutting(source / file.path, part)
        data = b"".join(slices.cut_blocks(source / file.path, cutting))
        assert len(data) == cutting.size
        (target / file.path).write_bytes(data)
    for file in shared:
        os.link(source / file.path, target / file.path)
    for name in ("model.safetensors.index.json", "config.json"):
        (target / name).write_bytes((source / name).read_bytes())


def _load(directory: Path) -> Model:
    """As exo loads a checkpoint, with the engram's hashing on a made-up token map."""
    model = cast(Model, load_model_checked(directory))
    layout = EngramLayout.from_args(model.args)
    token_map = [i % 40 for i in range(64)]
    for layer in model.layers:
        if layer.engram is not None:
            hasher = NgramHasher(layout, layer.engram.layer_index, token_map, 40, 2)
            layer.engram.attach(hasher, None)
    return model


# --- running ---------------------------------------------------------------------------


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
    checkpoint: str | None,
) -> None:
    os.environ["MLX_HOSTFILE"] = hostfile_path
    os.environ["MLX_RANK"] = str(rank)
    try:
        group = mx.distributed.init(backend="ring", strict=True)
        if checkpoint is None:
            loader = tensor_auto_parallel(_model(quantized), group, units)
        else:
            sliced = _load(Path(checkpoint) / slices.SLICES_DIR / f"rank{rank}")
            loader = tensor_auto_parallel(sliced, group, units, presliced=True)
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
    quantized: bool,
    units: list[int] | None,
    base_port: int,
    checkpoint: Path | None = None,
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
                args=(
                    quantized,
                    units,
                    rank,
                    hostfile_path,
                    result_queue,
                    None if checkpoint is None else str(checkpoint),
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


def test_ranks_that_load_their_part_of_the_files_match_a_single_device(
    tmp_path: Path,
) -> None:
    units = [3, 2, 1]
    names = _checkpoint(tmp_path)
    for rank in range(len(units)):
        _cut(tmp_path, names, units, rank)
    single = np.array(_generate(_load(tmp_path)))
    sharded = np.array(_sharded_logits(False, units, 29762, tmp_path))
    np.testing.assert_allclose(sharded, single, rtol=1e-3, atol=2e-3)
    assert np.array_equal(sharded.argmax(axis=-1), single.argmax(axis=-1))
