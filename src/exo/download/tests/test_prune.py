"""Files whose layers moved to another node are deleted here, and only those."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from exo.download import store
from exo.download.coordinator import DownloadCoordinator
from exo.download.hub import RepoFile
from exo.download.peers import MODEL_FILE_PATH, Peer
from exo.download.store import Manifest
from exo.download.transfer import DownloadSettings
from exo.shared.models.model_cards import ModelCard, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.commands import ForwarderDownloadCommand
from exo.shared.types.common import ModelId, NodeId
from exo.shared.types.events import Event, NodeDownloadProgress
from exo.shared.types.memory import Memory
from exo.shared.types.state import State
from exo.shared.types.worker.downloads import DownloadCompleted, DownloadProgress
from exo.shared.types.worker.instances import InstanceId, MlxRingInstance
from exo.shared.types.worker.runners import (
    RunnerId,
    RunnerLoading,
    RunnerReady,
    RunnerRunning,
    RunnerStatus,
    ShardAssignments,
)
from exo.shared.types.worker.shards import (
    PipelineShardMetadata,
    ShardMetadata,
    TensorShardMetadata,
)
from exo.utils.channels import channel

REPO = ModelId("fake-org/tiny")
HERE = NodeId("here")
OTHER = NodeId("other")
COMMIT = "c1"
INDEX = "model.safetensors.index.json"
# Layers 1 and 2 share a file; the embeddings are in the first one
WEIGHT_MAP = {
    "model.embed_tokens.weight": "s0.safetensors",
    "model.layers.0.weight": "s0.safetensors",
    "model.layers.1.weight": "s12.safetensors",
    "model.layers.2.weight": "s12.safetensors",
    "model.layers.3.weight": "s3.safetensors",
}
CARD = ModelCard(
    model_id=REPO,
    storage_size=Memory.from_bytes(1000),
    n_layers=4,
    hidden_size=64,
    supports_tensor=True,
    tasks=[ModelTask.TextGeneration],
    backends=[Backend.MlxMetal],
)


@pytest.fixture(autouse=True)
def _per_node_download(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")


def pipeline(start: int, end: int) -> ShardMetadata:
    return PipelineShardMetadata(
        model_card=CARD,
        device_rank=0 if start == 0 else 1,
        world_size=2,
        start_layer=start,
        end_layer=end,
        n_layers=4,
    )


def tensor(rank: int) -> ShardMetadata:
    return TensorShardMetadata(
        model_card=CARD,
        device_rank=rank,
        world_size=2,
        start_layer=0,
        end_layer=4,
        n_layers=4,
    )


def cluster(
    *instances: Mapping[NodeId, ShardMetadata], status: RunnerStatus | None = None
) -> State:
    """A state with these instances; ``status`` is the last runner's (others are ready)"""
    placed: dict[InstanceId, MlxRingInstance] = {}
    runners: dict[RunnerId, RunnerStatus] = {}
    for shards in instances:
        by_node = {node: RunnerId() for node in shards}
        instance = MlxRingInstance(
            instance_id=InstanceId(),
            shard_assignments=ShardAssignments(
                model_id=REPO,
                runner_to_shard={by_node[n]: s for n, s in shards.items()},
                node_to_runner=by_node,
            ),
            hosts_by_node={},
            ephemeral_port=1,
        )
        placed[instance.instance_id] = instance
        runners |= {runner: RunnerReady() for runner in by_node.values()}
    if status is not None:
        runners[list(runners)[-1]] = status
    return State(instances=placed, runners=runners)


@dataclass
class OtherNode:
    """Answers for the files it has, as exo.api.cluster_routes does"""

    files: set[str]
    commit: str = COMMIT
    on_request: Callable[[], None] = lambda: None
    asked: list[str] = field(default_factory=list[str])

    @asynccontextmanager
    async def serving(self, directory: Path) -> AsyncIterator[Peer]:
        async def model_file(request: web.Request) -> web.StreamResponse:
            path = request.query["path"]
            self.asked.append(path)
            self.on_request()
            if path not in self.files or request.query["commit"] != self.commit:
                return web.Response(status=404)
            return web.FileResponse(directory / path)

        app = web.Application()
        app.router.add_get(MODEL_FILE_PATH, model_file)
        async with TestServer(app) as server:
            yield Peer(str(OTHER), (f"http://127.0.0.1:{server.port}",))


ALL = frozenset(WEIGHT_MAP.values())


def write_copy(model_dir: Path) -> None:
    contents = {name: name.encode() * 10 for name in ALL}
    contents |= {INDEX: json.dumps({"weight_map": WEIGHT_MAP}).encode(), "config.json": b"{}"}
    model_dir.mkdir(parents=True)
    for path, content in contents.items():
        (model_dir / path).write_bytes(content)
    store.write_manifest(
        model_dir,
        Manifest(
            repo=str(REPO),
            commit=COMMIT,
            files=[RepoFile(path=p, size=len(c)) for p, c in contents.items()],
            complete=True,
        ),
    )


@dataclass
class Result:
    left: set[str]
    complete: bool
    statuses: list[DownloadProgress]


async def prune_once(
    tmp_path: Path,
    state: State | Callable[[], State],
    other: OtherNode | None,
    *,
    read_only: bool = False,
) -> Result:
    """One rescan of a node with a full copy, next to ``other`` (None: it is down)"""
    models, copy = tmp_path / "models", tmp_path / "models" / REPO.normalize()
    write_copy(copy)
    write_copy(tmp_path / "other")
    _, commands = channel[ForwarderDownloadCommand]()
    events, received = channel[Event]()
    with (
        patch.object(store, "EXO_MODELS_DIRS", () if read_only else (models,)),
        patch.object(store, "EXO_DEFAULT_MODELS_DIR", models),
        patch.object(store, "EXO_MODELS_READ_ONLY_DIRS", (models,) if read_only else ()),
    ):
        async with (other or OtherNode(set())).serving(tmp_path / "other") as peer:
            peers = [Peer(str(OTHER), ("http://127.0.0.1:1",))] if other is None else [peer]
            node = DownloadCoordinator(
                HERE,
                DownloadSettings(connect_timeout=2, idle_timeout=2, metadata_timeout=2),
                download_command_receiver=commands,
                event_sender=events,
                peers=lambda _: peers,
                cluster_state=state if callable(state) else lambda: state,
            )
            await node._rescan(CARD, announce_idle=False)  # pyright: ignore[reportPrivateUsage]
            await node._prune(REPO)  # pyright: ignore[reportPrivateUsage]
        manifest = store.read_manifest(copy)
    assert manifest is not None
    assert (copy / INDEX).is_file() and (copy / "config.json").is_file()
    return Result(
        {p.name for p in copy.glob("*.safetensors")},
        manifest.complete,
        [
            e.download_progress
            for e in received.collect()
            if isinstance(e, NodeDownloadProgress)
        ],
    )


async def test_files_of_layers_that_moved_are_deleted(tmp_path: Path) -> None:
    state = cluster(
        {HERE: pipeline(0, 1), OTHER: pipeline(1, 4)}, status=RunnerRunning()
    )
    result = await prune_once(tmp_path, state, OtherNode(set(ALL)))
    assert result.left == {"s0.safetensors"}
    assert not result.complete
    # what is left is still reported as this node's complete part
    last = result.statuses[-1]
    assert isinstance(last, DownloadCompleted)
    assert last.shard_metadata == pipeline(0, 1)


async def test_a_file_on_the_boundary_and_shared_files_stay(tmp_path: Path) -> None:
    state = cluster({HERE: pipeline(2, 4), OTHER: pipeline(0, 2)})
    # Layer 2 is in s12 with layer 1, and s0 has the embeddings
    result = await prune_once(tmp_path, state, OtherNode(set(ALL)))
    assert result.left == ALL
    assert result.complete


@pytest.mark.parametrize(
    "other",
    [None, OtherNode(set()), OtherNode(set(ALL), commit="c2")],
    ids=["down", "without the files", "another commit"],
)
async def test_nothing_is_deleted_unless_the_other_node_has_it(
    tmp_path: Path, other: OtherNode | None
) -> None:
    state = cluster({HERE: pipeline(0, 1), OTHER: pipeline(1, 4)})
    result = await prune_once(tmp_path, state, other)
    assert result.left == ALL
    assert result.complete


async def test_only_the_files_the_other_node_has_are_deleted(tmp_path: Path) -> None:
    state = cluster({HERE: pipeline(0, 1), OTHER: pipeline(1, 4)})
    result = await prune_once(tmp_path, state, OtherNode({"s3.safetensors"}))
    assert result.left == {"s0.safetensors", "s12.safetensors"}


@pytest.mark.parametrize(
    "state",
    [
        State(),
        cluster({OTHER: pipeline(0, 4)}),
        cluster({HERE: tensor(0), OTHER: tensor(1)}),
        cluster(
            {HERE: pipeline(0, 1), OTHER: pipeline(1, 4)},
            {HERE: tensor(0), OTHER: tensor(1)},
        ),
        cluster(
            {HERE: pipeline(0, 1), OTHER: pipeline(1, 4)}, status=RunnerLoading()
        ),
        cluster(
            {HERE: pipeline(0, 1), OTHER: pipeline(1, 4)},
            {HERE: pipeline(1, 4), OTHER: pipeline(0, 1)},
        ),
    ],
    ids=[
        "no instance",
        "not placed here",
        "tensor",
        "tensor too",
        "still loading",
        "another instance needs the rest",
    ],
)
async def test_nothing_is_deleted_or_asked_for(tmp_path: Path, state: State) -> None:
    other = OtherNode(set(ALL))
    result = await prune_once(tmp_path, state, other)
    assert result.left == ALL
    assert result.complete
    assert other.asked == []


async def test_a_read_only_copy_is_left_alone(tmp_path: Path) -> None:
    state = cluster({HERE: pipeline(0, 1), OTHER: pipeline(1, 4)})
    result = await prune_once(tmp_path, state, OtherNode(set(ALL)), read_only=True)
    assert result.left == ALL


async def test_off_without_per_node_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXO_PER_NODE_DOWNLOAD")
    state = cluster({HERE: pipeline(0, 1), OTHER: pipeline(1, 4)})
    assert (await prune_once(tmp_path, state, OtherNode(set(ALL)))).left == ALL


async def test_a_placement_that_changes_while_asking_stops_it(tmp_path: Path) -> None:
    states = [cluster({HERE: pipeline(0, 1), OTHER: pipeline(1, 4)})]
    other = OtherNode(set(ALL), on_request=lambda: states.append(State()))
    result = await prune_once(tmp_path, lambda: states[-1], other)
    assert other.asked
    assert result.left == ALL
