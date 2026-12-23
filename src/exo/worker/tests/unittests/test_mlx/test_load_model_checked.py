"""load_model_checked refuses checkpoints that leave model parameters unset."""

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.llama import Model, ModelArgs

from exo.shared.models.model_cards import ModelCard, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.common import ModelId
from exo.shared.types.memory import Memory
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.utils_mlx import MissingWeightsError, load_model_checked

CONFIG = {
    "model_type": "llama",
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-5,
    "vocab_size": 64,
    "tie_word_embeddings": False,
}


def _write_checkpoint(directory: Path, drop: str | None = None) -> None:
    model = Model(ModelArgs.from_dict(CONFIG))  # pyright: ignore[reportUnknownMemberType]
    weights = dict(cast(list[tuple[str, mx.array]], tree_flatten(model.parameters())))
    if drop is not None:
        del weights[drop]
    weights["model.layers.9.extra.weight"] = mx.zeros((2,))  # unused tensor: tolerated
    mx.save_safetensors(str(directory / "model.safetensors"), weights)  # pyright: ignore[reportUnknownMemberType]
    (directory / "config.json").write_text(json.dumps(CONFIG))


def test_complete_checkpoint_loads(tmp_path: Path) -> None:
    _write_checkpoint(tmp_path)
    model = load_model_checked(tmp_path)
    assert len(tree_flatten(model.parameters())) > 0


def test_missing_parameter_is_refused(tmp_path: Path) -> None:
    _write_checkpoint(tmp_path, drop="model.layers.1.self_attn.q_proj.weight")
    with pytest.raises(MissingWeightsError, match="model.layers.1.self_attn.q_proj"):
        load_model_checked(tmp_path)


def _pipeline_shard(start: int, end: int) -> PipelineShardMetadata:
    card = ModelCard(
        model_id=ModelId("test/llama"),
        storage_size=Memory.from_bytes(1024),
        n_layers=2,
        hidden_size=32,
        supports_tensor=False,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
    )
    return PipelineShardMetadata(
        model_card=card,
        device_rank=0 if start == 0 else 1,
        world_size=2,
        start_layer=start,
        end_layer=end,
        n_layers=2,
    )


def test_partial_pipeline_shard_allows_missing_other_layer_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")
    _write_checkpoint(tmp_path, drop="model.layers.1.self_attn.q_proj.weight")
    model = load_model_checked(tmp_path, _pipeline_shard(0, 1))
    assert len(tree_flatten(model.parameters())) > 0


def test_partial_pipeline_shard_refuses_missing_own_layer_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")
    _write_checkpoint(tmp_path, drop="model.layers.0.self_attn.q_proj.weight")
    with pytest.raises(MissingWeightsError, match="model.layers.0.self_attn.q_proj"):
        load_model_checked(tmp_path, _pipeline_shard(0, 1))
