"""Unit tests for per-node pipeline shard file selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exo.download import shard_files, store
from exo.download.download_utils import downloaded_total
from exo.download.hub import RepoFile
from exo.download.store import Manifest
from exo.shared.models.model_cards import ModelCard, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.common import ModelId
from exo.shared.types.memory import Memory
from exo.shared.types.worker.shards import (
    PipelineShardMetadata,
    TensorShardMetadata,
    whole_model_shard,
)


def _card(n_layers: int = 4) -> ModelCard:
    return ModelCard(
        model_id=ModelId("fake-org/tiny"),
        storage_size=Memory.from_bytes(1000),
        n_layers=n_layers,
        hidden_size=64,
        supports_tensor=True,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
    )


def _pipeline_shard(start: int, end: int, n_layers: int = 4) -> PipelineShardMetadata:
    return PipelineShardMetadata(
        model_card=_card(n_layers),
        device_rank=0 if start == 0 else 1,
        world_size=2,
        start_layer=start,
        end_layer=end,
        n_layers=n_layers,
    )


def _repo_file(path: str, size: int = 100) -> RepoFile:
    return RepoFile(path=path, size=size, sha256="a" * 64)


class TestLayerOf:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("model.layers.0.self_attn.q_proj.weight", 0),
            ("model.layers.12.mlp.down_proj.weight", 12),
            ("language_model.model.layers.3.input_layernorm.weight", 3),
            ("language_model.layers.7.mlp.weight", 7),
            ("model.language_model.layers.5.self_attn.weight", 5),
            ("layers.2.ffn.experts.0.weight", 2),
        ],
    )
    def test_recognized_text_layer_prefixes(self, key: str, expected: int) -> None:
        assert shard_files.layer_of(key) == expected

    @pytest.mark.parametrize(
        "key",
        [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.norm.weight",
            "vision_tower.encoder.layers.0.self_attn.weight",
            "model.visual.blocks.0.attn.weight",
            "multi_modal_projector.linear_1.weight",
            "vision.layers.3.weight",
        ],
    )
    def test_shared_and_vision_keys_return_none(self, key: str) -> None:
        assert shard_files.layer_of(key) is None


class TestFilesForLayers:
    def test_selects_own_layers_shared_and_mtp_on_last_rank(self) -> None:
        weight_map = {
            "model.embed_tokens.weight": "shard-01.safetensors",
            "model.layers.0.weight": "shard-01.safetensors",
            "model.layers.1.weight": "shard-02.safetensors",
            "model.layers.2.weight": "shard-02.safetensors",
            "model.layers.3.weight": "shard-03.safetensors",
            "model.layers.4.mtp.weight": "shard-04.safetensors",
            "model.norm.weight": "shard-03.safetensors",
            "vision_tower.layers.0.weight": "vision.safetensors",
        }
        # First rank [0, 2): layers 0, 1 + shared (embed, norm, vision). No MTP.
        assert shard_files.files_for_layers(weight_map, 0, 2, n_layers=4) == {
            "shard-01.safetensors",
            "shard-02.safetensors",
            "shard-03.safetensors",
            "vision.safetensors",
        }
        # Middle rank [1, 2): layer 1 (in shard-02) + shared (shard-01, shard-03, vision)
        assert shard_files.files_for_layers(weight_map, 1, 2, n_layers=4) == {
            "shard-01.safetensors",
            "shard-02.safetensors",
            "shard-03.safetensors",
            "vision.safetensors",
        }
        # Last rank [2, 4): layers 2, 3 + MTP layer 4 + shared
        assert shard_files.files_for_layers(weight_map, 2, 4, n_layers=4) == {
            "shard-01.safetensors",
            "shard-02.safetensors",
            "shard-03.safetensors",
            "shard-04.safetensors",
            "vision.safetensors",
        }

    def test_file_spanning_multiple_layers_is_included_for_any_overlap(self) -> None:
        weight_map = {
            "model.layers.0.weight": "a.safetensors",
            "model.layers.1.weight": "shared-1-2.safetensors",
            "model.layers.2.weight": "shared-1-2.safetensors",
            "model.layers.3.weight": "b.safetensors",
        }
        assert shard_files.files_for_layers(weight_map, 0, 2, n_layers=4) == {
            "a.safetensors",
            "shared-1-2.safetensors",
        }
        assert shard_files.files_for_layers(weight_map, 2, 4, n_layers=4) == {
            "shared-1-2.safetensors",
            "b.safetensors",
        }


class TestNeededFiles:
    def _setup_dir(self, tmp_path: Path) -> list[RepoFile]:
        index = {
            "metadata": {"total_size": 400},
            "weight_map": {
                "model.layers.0.weight": "s1.safetensors",
                "model.layers.1.weight": "s2.safetensors",
                "model.layers.2.weight": "s3.safetensors",
                "model.layers.3.weight": "s4.safetensors",
            },
        }
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
        return [
            _repo_file("config.json", 10),
            _repo_file("model.safetensors.index.json", 50),
            _repo_file("s1.safetensors", 100),
            _repo_file("s2.safetensors", 100),
            _repo_file("s3.safetensors", 100),
            _repo_file("s4.safetensors", 100),
            _repo_file("unindexed-vision.safetensors", 80),
        ]

    def test_disabled_by_default_returns_all_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EXO_PER_NODE_DOWNLOAD", raising=False)
        files = self._setup_dir(tmp_path)
        shard = _pipeline_shard(0, 2, n_layers=4)
        assert not shard_files.is_partial(shard)
        assert shard_files.needed_files(tmp_path, files, shard) == files

    def test_enabled_filters_to_shard_and_keeps_configs_and_unindexed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")
        files = self._setup_dir(tmp_path)
        shard = _pipeline_shard(0, 2, n_layers=4)
        got = [f.path for f in shard_files.needed_files(tmp_path, files, shard)]
        assert got == [
            "config.json",
            "model.safetensors.index.json",
            "s1.safetensors",
            "s2.safetensors",
            "unindexed-vision.safetensors",
        ]

    def test_whole_and_tensor_shards_are_not_partial(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")
        files = self._setup_dir(tmp_path)
        whole = whole_model_shard(_card(4))
        tensor = TensorShardMetadata(
            model_card=_card(4),
            device_rank=0,
            world_size=2,
            start_layer=0,
            end_layer=4,
            n_layers=4,
        )
        assert not shard_files.is_partial(whole)
        assert not shard_files.is_partial(tensor)
        assert shard_files.needed_files(tmp_path, files, whole) == files
        assert shard_files.needed_files(tmp_path, files, tensor) == files

    def test_downloaded_total_counts_only_the_shards_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = self._setup_dir(tmp_path)
        store.write_manifest(
            tmp_path, Manifest(repo="fake-org/tiny", commit="c" * 40, files=files)
        )
        shard = _pipeline_shard(0, 2, n_layers=4)

        monkeypatch.delenv("EXO_PER_NODE_DOWNLOAD", raising=False)
        assert downloaded_total(tmp_path, shard) == shard.model_card.storage_size

        monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")
        # config 10 + index 50 + s1 100 + s2 100 + unindexed 80
        assert downloaded_total(tmp_path, shard) == Memory.from_bytes(340)

    def test_missing_index_falls_back_to_all_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")
        files = [
            _repo_file("config.json", 10),
            _repo_file("model.safetensors.index.json", 50),
            _repo_file("s1.safetensors", 100),
            _repo_file("s2.safetensors", 100),
        ]
        shard = _pipeline_shard(0, 1, n_layers=2)
        assert shard_files.needed_files(tmp_path, files, shard) == files
