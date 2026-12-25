"""Weight files every rank keeps whole, because the model reads tensors from them while it
runs (DeepSeek V4.1's engram tables): parts link to them, and one rank downloads them."""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import numpy as np
import pytest

from exo.download import slice_transfer, slices, store
from exo.download.hub import Hub, RepoFile
from exo.download.peers import PeerHub
from exo.download.slice_transfer import Cluster, Slicer
from exo.download.store import Manifest
from exo.download.tests.test_slices import SETTINGS, OtherNode, safetensors, serving
from exo.download.transfer import Locks, Part, Progress
from exo.shared.types.common import ModelId

REPO = ModelId("fake-org/deepseek")
UNITS = [2, 1]
INDEX = "model.safetensors.index.json"
ENGRAM = "model-00003-of-00003.safetensors"
COMMIT = "c" * 40

_TENSORS: dict[str, dict[str, tuple[str, np.ndarray]]] = {
    "model-00001-of-00003.safetensors": {
        "layers.0.attn.wq_b.weight": (
            "F8_E4M3",
            np.arange(96, dtype=np.uint8).reshape(12, 8),
        ),
        "layers.0.attn.wq_b.scale": (
            "F8_E8M0",
            np.arange(12, dtype=np.uint8).reshape(12, 1),
        ),
    },
    "model-00002-of-00003.safetensors": {
        "layers.0.ffn.experts.0.w2.weight": (
            "U8",
            np.arange(96, dtype=np.uint8).reshape(4, 24),
        )
    },
    ENGRAM: {
        "layers.1.engram.embed.weight": ("F8_E4M3", np.zeros((50, 8), dtype=np.uint8)),
        "layers.1.engram.embed.scale": ("F8_E8M0", np.zeros((50, 1), dtype=np.uint8)),
        "layers.1.engram.q_weight": ("BF16", np.zeros((4, 8), dtype=np.uint16)),
    },
}
FILES: dict[str, bytes] = {
    name: safetensors(tensors) for name, tensors in _TENSORS.items()
} | {
    INDEX: json.dumps(
        {"weight_map": {key: name for name, t in _TENSORS.items() for key in t}}
    ).encode(),
    "config.json": b'{"model_type": "deepseek_v41"}',
}


def _files() -> list[RepoFile]:
    return [RepoFile(path=name, size=len(content)) for name, content in FILES.items()]


def _copy(directory: Path, without: tuple[str, ...] = ()) -> Manifest:
    directory.mkdir(parents=True)
    for name, content in FILES.items():
        if name not in without:
            (directory / name).write_bytes(content)
    manifest = Manifest(repo=str(REPO), commit=COMMIT, files=_files(), complete=False)
    store.write_manifest(directory, manifest)
    return manifest


def _part(rank: int) -> slices.Layout:
    part = slices.layout("deepseek_v41", UNITS, rank)
    assert part is not None
    return part


def test_a_file_with_tables_is_kept_whole_by_every_rank(tmp_path: Path) -> None:
    _copy(tmp_path / "model")
    for rank in range(len(UNITS)):
        part = _part(rank)
        split = slices.split_files(tmp_path / "model", _files(), part.table)
        assert split is not None and ENGRAM not in [f.path for f in split]
        shared = slices.shared_files(tmp_path / "model", _files(), part.table)
        assert [f.path for f in shared] == [ENGRAM]
        kept = slices.sources(tmp_path / "model", _files(), part)
        assert kept is not None and ENGRAM in [f.path for f in kept]


def test_a_file_with_tables_and_split_tensors_is_not_sliced(tmp_path: Path) -> None:
    _copy(tmp_path / "model")
    weight_map = {
        "layers.0.attn.wq_b.weight": ENGRAM,
        "layers.1.engram.embed.weight": ENGRAM,
    }
    (tmp_path / "model" / INDEX).write_text(json.dumps({"weight_map": weight_map}))
    assert not slices.can_slice(tmp_path / "model", _files(), _part(0))


def test_converted_names_are_not_sliced() -> None:
    table = _part(0).table
    assert table.rule("model.layers.0.self_attn.q_b_proj.weight") is None
    assert table.rule("layers.0.attn.new.weight") is None


async def test_the_part_links_to_the_file_with_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    directory = tmp_path / "model"
    manifest = _copy(directory)
    part = _part(1)
    async with (
        Hub.connect(
            connect_timeout=2, idle_timeout=2, metadata_timeout=2
        ) as huggingface,
        PeerHub.connect(huggingface, list) as hub,
    ):
        await Slicer(
            hub, REPO, directory, manifest, part, Progress(), SETTINGS, Locks()
        ).run()
    sliced = slices.slices_dir(directory, COMMIT, part)
    assert (sliced / ENGRAM).samefile(directory / ENGRAM)
    assert slices.is_complete(directory, COMMIT, manifest.files, part)


async def _wait(
    directory: Path, rank: int, owner: OtherNode, *, downloading: bool
) -> None:
    manifest = store.read_manifest(directory)
    assert manifest is not None
    whole = Part(REPO, directory, manifest)
    shared = next(f for f in manifest.files if f.path == ENGRAM)
    async with (
        serving(owner) as peers,
        Hub.connect(
            connect_timeout=2, idle_timeout=2, metadata_timeout=2
        ) as huggingface,
        PeerHub.connect(huggingface, lambda: peers) as hub,
    ):
        wait = await slice_transfer.owner_first(
            hub,
            Cluster(lambda: {0: "node0", 1: "node1"}, lambda _node: downloading),
            whole,
            _part(rank),
            SETTINGS,
            Progress().clock,
        )
        await wait(whole, shared)


async def test_the_owner_of_a_shared_file_does_not_wait(tmp_path: Path) -> None:
    _copy(tmp_path / "model", without=(ENGRAM,))
    _copy(tmp_path / "node1", without=(ENGRAM,))
    with anyio.fail_after(SETTINGS.slice_patience / 2):
        await _wait(
            tmp_path / "model",
            0,
            OtherNode("node1", tmp_path / "node1"),
            downloading=True,
        )


async def test_others_wait_until_the_owner_has_a_shared_file(tmp_path: Path) -> None:
    _copy(tmp_path / "model", without=(ENGRAM,))
    _copy(tmp_path / "node0", without=(ENGRAM,))
    arrived = False

    async def arrive() -> None:
        nonlocal arrived
        await anyio.sleep(2 * SETTINGS.slice_patience)
        (tmp_path / "node0" / ENGRAM).write_bytes(FILES[ENGRAM])
        arrived = True

    with anyio.fail_after(20):
        async with anyio.create_task_group() as group:
            group.start_soon(arrive)
            await _wait(
                tmp_path / "model",
                1,
                OtherNode("node0", tmp_path / "node0"),
                downloading=True,
            )
            assert arrived


async def test_a_shared_file_nobody_fetches_is_not_waited_for_forever(
    tmp_path: Path,
) -> None:
    _copy(tmp_path / "model", without=(ENGRAM,))
    _copy(tmp_path / "node0", without=(ENGRAM,))
    with anyio.fail_after(20):
        await _wait(
            tmp_path / "model",
            1,
            OtherNode("node0", tmp_path / "node0"),
            downloading=False,
        )
