"""A tensor parallel rank's part of the weight files: cut here or by another node, and the move
from a full copy to the part, whatever interrupts it."""

from __future__ import annotations

import json
import struct
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from unittest.mock import patch

import anyio
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI
from fastapi.testclient import TestClient

from exo.api import cluster_routes
from exo.api.cluster_routes import ClusterRoutes
from exo.download import slice_transfer, slices, store
from exo.download.coordinator import DownloadCoordinator
from exo.download.download_utils import build_model_path
from exo.download.hub import Hub, PermanentError, RepoFile
from exo.download.peers import MODEL_FILE_PATH, MODEL_SLICE_PATH, Peer, PeerHub
from exo.download.slice_transfer import Cluster, Slicer
from exo.download.store import Manifest, NotEnoughSpaceError
from exo.download.tests.fake_hub import FakeHub, FakeRepo
from exo.download.transfer import DownloadSettings, Locks, Progress
from exo.shared.models import model_cards
from exo.shared.models.model_cards import ModelCard, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.commands import ForwarderDownloadCommand, StartDownload
from exo.shared.types.common import ModelId, NodeId, SystemId
from exo.shared.types.events import Event, NodeDownloadProgress
from exo.shared.types.memory import Memory
from exo.shared.types.state import State
from exo.shared.types.worker.downloads import (
    DownloadCompleted,
    DownloadFailed,
    DownloadProgress,
)
from exo.shared.types.worker.instances import InstanceId, MlxRingInstance
from exo.shared.types.worker.runners import (
    RunnerId,
    RunnerLoading,
    RunnerReady,
    RunnerStatus,
    ShardAssignments,
)
from exo.shared.types.worker.shards import (
    PipelineShardMetadata,
    TensorShardMetadata,
    covers,
    whole_model_shard,
)
from exo.utils.channels import channel

REPO = ModelId("fake-org/kimi")
UNITS = [3, 2, 1]
NODES = {0: "node0", 1: "node1", 2: "node2"}
INDEX = "model.safetensors.index.json"
VISION = "vision/vision-00001.safetensors"
SETTINGS = DownloadSettings(
    idle_timeout=2,
    connect_timeout=2,
    metadata_timeout=2,
    retry_base=0.01,
    retry_cap=0.05,
    slice_poll_interval=0.02,
    slice_patience=0.2,
)
CARD = ModelCard(
    model_id=REPO,
    model_type="kimi_k31",
    storage_size=Memory.from_bytes(1000),
    n_layers=6,
    hidden_size=8,
    supports_tensor=True,
    tasks=[ModelTask.TextGeneration],
    backends=[Backend.MlxMetal],
)

# --- a checkpoint ----------------------------------------------------------------------

_DTYPES = {"F32": np.uint32, "U32": np.uint32, "U8": np.uint8, "BF16": np.uint16}


def safetensors(tensors: Mapping[str, tuple[str, np.ndarray]]) -> bytes:
    header: dict[str, object] = {"__metadata__": {"format": "mlx"}}
    data = b""
    for name, (dtype, array) in tensors.items():
        raw = array.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(array.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + data


def parse(content: bytes) -> dict[str, np.ndarray]:
    (length,) = cast(tuple[int], struct.unpack("<Q", content[:8]))
    header = cast(dict[str, dict[str, object]], json.loads(content[8 : 8 + length]))
    assert header.pop("__metadata__") == {"format": "mlx"}
    result: dict[str, np.ndarray] = {}
    end = 0
    for name, tensor in header.items():
        first, last = cast(list[int], tensor["data_offsets"])
        assert first == end
        end = last
        result[name] = np.frombuffer(
            content[8 + length + first : 8 + length + last],
            dtype=_DTYPES[cast(str, tensor["dtype"])],
        ).reshape(cast(list[int], tensor["shape"]))
    assert 8 + length + end == len(content)
    return result


def _checkpoint() -> tuple[dict[str, bytes], dict[str, dict[str, np.ndarray]]]:
    """Files by name, and each one's tensors: six of about the same size, one per layer."""
    rng = np.random.default_rng(0)

    def random(dtype: str, *shape: int) -> tuple[str, np.ndarray]:
        kind = _DTYPES[dtype]
        return dtype, rng.integers(0, np.iinfo(kind).max, shape, dtype=kind)

    files: dict[str, bytes] = {}
    arrays: dict[str, dict[str, np.ndarray]] = {}
    weight_map: dict[str, str] = {}
    for layer in range(6):
        prefix = f"language_model.model.layers.{layer}."
        tensors = {
            prefix + "self_attn.qkv_proj.weight": random("BF16", 3 * 12, 8),
            prefix + "self_attn.o_proj.weight": random("BF16", 8, 12),
            prefix + "self_attn.A_log": random("F32", 6),
            prefix + "mlp.switch_mlp.up_proj.weight": random("U32", 4, 12, 256),
            prefix + "mlp.switch_mlp.up_proj.scales": random("U8", 4, 12, 64),
            prefix + "mlp.switch_mlp.down_proj.weight": random("U32", 4, 8, 24),
            prefix + "mlp.switch_mlp.down_proj.scales": random("U8", 4, 8, 6),
            prefix + "input_layernorm.weight": random("BF16", 8),
        }
        name = f"model-{layer + 1:05d}-of-00006.safetensors"
        files[name] = safetensors(tensors)
        arrays[name] = {key: array for key, (_, array) in tensors.items()}
        weight_map |= dict.fromkeys(tensors, name)
    files |= {
        INDEX: json.dumps({"weight_map": weight_map}).encode(),
        "config.json": b'{"model_type": "kimi_k31"}',
        VISION: safetensors({"tower.weight": random("BF16", 5, 5)}),
    }
    return files, arrays


FILES, ARRAYS = _checkpoint()
WEIGHTS = sorted(ARRAYS)
# In proportion to the units: three files, two and one
OWN = {0: set(WEIGHTS[:3]), 1: set(WEIGHTS[3:5]), 2: set(WEIGHTS[5:])}


def expected_part(name: str, rank: int) -> dict[str, np.ndarray]:
    """The rank's part of a file, cut with numpy"""
    first, last = sum(UNITS[:rank]), sum(UNITS[: rank + 1])
    result: dict[str, np.ndarray] = {}
    for key, array in ARRAYS[name].items():
        if "qkv_proj" in key:
            q, k, v = np.split(array, 3)
            array = np.concatenate([x[2 * first : 2 * last] for x in (q, k, v)])
        elif "up_proj" in key or "o_proj" in key:
            array = array[:, 2 * first : 2 * last]
        elif "down_proj.weight" in key:
            array = array[..., 4 * first : 4 * last]
        elif "down_proj.scales" in key or "A_log" in key:
            array = array[..., first:last]
        result[key] = array
    return result


def part_of(rank: int, units: Sequence[int] = UNITS) -> slices.Layout:
    part = slices.layout("kimi_k31", units, rank)
    assert part is not None
    return part


def tensor(rank: int, units: list[int] | None = UNITS) -> TensorShardMetadata:
    return TensorShardMetadata(
        model_card=CARD,
        device_rank=rank,
        world_size=3 if units is None else len(units),
        start_layer=0,
        end_layer=6,
        n_layers=6,
        units=units,
    )


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    monkeypatch.setenv("EXO_PER_NODE_DOWNLOAD", "1")
    monkeypatch.delenv(slices.KEEP_SOURCES_VARIABLE, raising=False)


# --- nodes --------------------------------------------------------------------------------


@pytest.fixture
async def hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[FakeHub]:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    for key in ("HF_TOKEN", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(key, raising=False)
    async with FakeHub() as fake:
        monkeypatch.setenv("HF_ENDPOINT", fake.url)
        fake.add_repo(FakeRepo(str(REPO), FILES))
        yield fake


def commit_of(hub: FakeHub) -> str:
    return hub.repos[str(REPO)].main.sha


def write_copy(models: Path, hub: FakeHub, weights: set[str] | None = None) -> Path:
    """A node's copy of the model: whole, or with only these weight files"""
    commit = hub.repos[str(REPO)].main
    directory = models / REPO.normalize()
    for path, content in FILES.items():
        if weights is None or path not in WEIGHTS or path in weights:
            (directory / path).parent.mkdir(parents=True, exist_ok=True)
            (directory / path).write_bytes(content)
    store.write_manifest(
        directory,
        Manifest(
            repo=str(REPO),
            commit=commit.sha,
            files=[
                RepoFile(path=path, size=blob.size, sha256=blob.sha256)
                if blob.lfs
                else RepoFile(path=path, size=blob.size, git_sha1=blob.git_sha1)
                for path, blob in commit.files.items()
            ],
            complete=weights is None,
        ),
    )
    return directory


@dataclass
class OtherNode:
    """Hands out what is in ``directory``, as exo.api.cluster_routes does"""

    name: str
    directory: Path
    change: Callable[[bytes], bytes] = lambda body: body
    on_request: Callable[[], None] = lambda: None
    cut_for: list[str] = field(default_factory=list[str])
    sent_whole: set[str] = field(default_factory=set[str])

    async def model_file(self, request: web.Request) -> web.StreamResponse:
        self.on_request()
        path = self.directory / request.query["path"]
        if not path.exists():
            return web.Response(status=404)
        if request.headers.get("Range", "bytes=0-") == "bytes=0-":
            self.sent_whole.add(request.query["path"])
        return web.FileResponse(path)

    async def model_slice(self, request: web.Request) -> web.StreamResponse:
        query = request.query
        path = self.directory / query["path"]
        part = slice_transfer.parse_request(
            query["path"],
            query["family"],
            int(query["version"]),
            query["units"],
            int(query["rank"]),
        )
        assert part is not None
        if not path.exists():
            return web.Response(status=404)
        self.cut_for.append(query["path"])
        cutting = slices.plan_cutting(path, part)
        return web.Response(
            body=self.change(b"".join(slice_transfer.frames(path, cutting))),
            headers={"X-Slice-Size": str(cutting.size)},
        )

    @asynccontextmanager
    async def serving(self) -> AsyncIterator[Peer]:
        app = web.Application()
        app.router.add_get(MODEL_FILE_PATH, self.model_file)
        app.router.add_get(MODEL_SLICE_PATH, self.model_slice)
        async with TestServer(app) as server:
            yield Peer(self.name, (str(server.make_url("")).rstrip("/"),))


@asynccontextmanager
async def serving(*nodes: OtherNode) -> AsyncIterator[list[Peer]]:
    if not nodes:
        yield []
        return
    async with nodes[0].serving() as first, serving(*nodes[1:]) as rest:
        yield [first, *rest]


def others(tmp_path: Path, hub: FakeHub, *ranks: int) -> list[OtherNode]:
    """Nodes that hold the sources they keep"""
    return [
        OtherNode(NODES[r], write_copy(tmp_path / NODES[r], hub, OWN[r])) for r in ranks
    ]


async def slice_model(
    directory: Path,
    rank: int,
    peers: Sequence[Peer],
    *,
    nodes: Callable[[], dict[int, str] | None] = lambda: NODES,
    downloading: Callable[[str], bool] = lambda _node: False,
    settings: DownloadSettings = SETTINGS,
) -> Progress:
    manifest = store.read_manifest(directory)
    assert manifest is not None
    progress = Progress()
    async with (
        Hub.connect(
            connect_timeout=2, idle_timeout=2, metadata_timeout=2
        ) as huggingface,
        PeerHub.connect(huggingface, lambda: peers) as source,
    ):
        await Slicer(
            source,
            REPO,
            directory,
            manifest,
            part_of(rank),
            progress,
            settings,
            Locks(),
            Cluster(nodes, downloading),
        ).run()
    return progress


def weights_in(directory: Path) -> set[str]:
    return {path.name for path in directory.glob("*.safetensors")}


def check_part(directory: Path, hub: FakeHub, rank: int) -> None:
    """The part is complete and right, and nothing else is left beside it"""
    manifest = store.read_manifest(directory)
    assert manifest is not None
    part = part_of(rank)
    assert slices.is_complete(directory, manifest.commit, manifest.files, part)
    kept = slices.slices_dir(directory, commit_of(hub), part)
    for name in WEIGHTS:
        found = parse((kept / name).read_bytes())
        expected = expected_part(name, rank)
        assert found.keys() == expected.keys()
        for key, array in expected.items():
            np.testing.assert_array_equal(found[key], array, err_msg=key)
    files = {str(p.relative_to(kept)) for p in kept.rglob("*") if p.is_file()}
    assert files == {*WEIGHTS, INDEX, "config.json", slices.RECORD}
    # Not split, so it is where it was
    assert (directory / VISION).read_bytes() == FILES[VISION]


@contextmanager
def counting_cuts() -> Iterator[list[str]]:
    cut: list[str] = []
    original = slices.cut_blocks

    def counted(source: Path, cutting: slices.Cutting) -> Iterator[bytes]:
        cut.append(source.name)
        return original(source, cutting)

    with patch.object(slices, "cut_blocks", counted):
        yield cut


# --- cutting --------------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("read_apart", [True, False])
def test_a_part_is_what_numpy_cuts(tmp_path: Path, rank: int, read_apart: bool) -> None:
    for name in WEIGHTS:
        (tmp_path / name).write_bytes(FILES[name])
        with patch.object(slices, "_WORTH_A_READ", 1 if read_apart else 1 << 30):
            cutting = slices.plan_cutting(tmp_path / name, part_of(rank))
            data = b"".join(slices.cut_blocks(tmp_path / name, cutting))
        assert len(data) == cutting.size < len(FILES[name])
        found, expected = parse(data), expected_part(name, rank)
        assert found.keys() == expected.keys()
        for key, array in expected.items():
            np.testing.assert_array_equal(found[key], array, err_msg=key)


def test_every_source_has_one_owner_in_proportion_to_the_units() -> None:
    split = [RepoFile(path=n, size=len(FILES[n])) for n in WEIGHTS]
    owner = slices.owners(split, UNITS)
    assert owner == {name: rank for rank, names in OWN.items() for name in names}
    assert slices.owners(split[::-1], UNITS) == owner


def test_a_dimension_the_units_do_not_divide_is_refused(tmp_path: Path) -> None:
    name = WEIGHTS[0]
    (tmp_path / name).write_bytes(FILES[name])
    with pytest.raises(slices.SliceError, match="doesn't divide"):
        slices.plan_cutting(tmp_path / name, part_of(0, [3, 2, 2]))


def test_a_file_cut_short_is_an_error(tmp_path: Path) -> None:
    name = WEIGHTS[0]
    (tmp_path / name).write_bytes(FILES[name][:-100])
    cutting = slices.plan_cutting(tmp_path / name, part_of(2))
    with pytest.raises(slices.SliceError, match="shorter"):
        list(slices.cut_blocks(tmp_path / name, cutting))


def test_a_model_with_an_unknown_tensor_is_not_split(
    hub: FakeHub, tmp_path: Path
) -> None:
    directory = write_copy(tmp_path, hub)
    manifest = store.read_manifest(directory)
    assert manifest is not None
    assert slices.can_slice(directory, manifest.files, part_of(0))
    index = {"weight_map": {"model.layers.0.self_attn.new.weight": WEIGHTS[0]}}
    (directory / INDEX).write_text(json.dumps(index))
    assert not slices.can_slice(directory, manifest.files, part_of(0))


# --- from other nodes ------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 1, 2])
async def test_parts_of_files_that_are_not_here_come_from_their_owners(
    hub: FakeHub, tmp_path: Path, rank: int
) -> None:
    directory = write_copy(tmp_path / "models", hub, OWN[rank])
    nodes = others(tmp_path, hub, *({0, 1, 2} - {rank}))
    async with serving(*nodes) as peers:
        progress = await slice_model(directory, rank, peers)
    check_part(directory, hub, rank)
    assert weights_in(directory) == OWN[rank]
    assert hub.body_bytes() == 0
    assert progress.downloaded == progress.total
    assert progress.completed_files == len(WEIGHTS)


def _flip_a_bit(body: bytes) -> bytes:
    return body[:200] + bytes([body[200] ^ 1]) + body[201:]


def _cut_off(body: bytes) -> bytes:
    return body[:-300]


def _no_last_frame(body: bytes) -> bytes:
    """Whole blocks, but not all of them"""
    return body[: -slice_transfer._FRAME.size]  # pyright: ignore[reportPrivateUsage]


def _empty(_body: bytes) -> bytes:
    return b""


@pytest.mark.parametrize(
    "change",
    [_flip_a_bit, _cut_off, _no_last_frame, _empty],
    ids=["a changed bit", "cut off", "no last frame", "empty"],
)
async def test_a_bad_part_is_not_kept(
    hub: FakeHub, tmp_path: Path, change: Callable[[bytes], bytes]
) -> None:
    directory = write_copy(tmp_path / "models", hub, OWN[0])
    one, two = others(tmp_path, hub, 1, 2)
    one.change = change
    async with serving(one, two) as peers:
        await slice_model(directory, 0, peers)
    check_part(directory, hub, 0)
    # The files came whole instead, against Hugging Face's hashes, and only to be cut
    assert weights_in(directory) == OWN[0]
    assert one.sent_whole == OWN[1]
    assert two.sent_whole == set()
    assert hub.body_bytes() == 0
    # A node that sent a bad part isn't asked for it again
    assert sorted(one.cut_for) == sorted(OWN[1])


async def test_another_node_with_the_file_does_as_well(
    hub: FakeHub, tmp_path: Path
) -> None:
    directory = write_copy(tmp_path / "models", hub, OWN[0])
    one, two = others(tmp_path, hub, 1, 2)
    one.change = _flip_a_bit
    write_copy(tmp_path / NODES[2], hub)  # it hasn't given up its full copy yet
    async with serving(one, two) as peers:
        await slice_model(directory, 0, peers)
    check_part(directory, hub, 0)
    assert hub.body_bytes() == 0


async def test_a_file_no_node_has_is_fetched_whole_and_cut(
    hub: FakeHub, tmp_path: Path
) -> None:
    directory = write_copy(tmp_path / "models", hub, OWN[0])
    (one,) = others(tmp_path, hub, 1)
    dead = Peer(NODES[2], ("http://127.0.0.1:1",))
    async with serving(one) as peers:
        await slice_model(directory, 0, [dead, *peers])
    check_part(directory, hub, 0)
    assert weights_in(directory) == OWN[0]
    assert hub.body_bytes() == sum(len(FILES[name]) for name in OWN[2])


async def test_a_file_its_owner_is_still_downloading_is_waited_for(
    hub: FakeHub, tmp_path: Path
) -> None:
    directory = write_copy(tmp_path / "models", hub, OWN[0])
    one, two = others(tmp_path, hub, 1, 2)
    late = next(iter(OWN[2]))
    (two.directory / late).unlink()
    busy = {NODES[2]}

    async def arrive() -> None:
        await anyio.sleep(4 * SETTINGS.slice_patience)
        (two.directory / late).write_bytes(FILES[late])
        busy.clear()

    async with serving(one, two) as peers, anyio.create_task_group() as group:
        group.start_soon(arrive)
        await slice_model(directory, 0, peers, downloading=busy.__contains__)
    check_part(directory, hub, 0)
    assert hub.body_bytes() == 0


# --- from a full copy ------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 1, 2])
async def test_a_full_copy_becomes_the_part_and_the_sources_kept_here(
    hub: FakeHub, tmp_path: Path, rank: int
) -> None:
    directory = write_copy(tmp_path / "models", hub)
    nodes = others(tmp_path, hub, *({0, 1, 2} - {rank}))
    async with serving(*nodes) as peers:
        await slice_model(directory, rank, peers)
        check_part(directory, hub, rank)
        assert weights_in(directory) == OWN[rank]
        manifest = store.read_manifest(directory)
        assert manifest is not None and not manifest.complete
        # Everything was cut from the files here
        assert all(node.cut_for == [] for node in nodes)
        # ... and once only
        with counting_cuts() as cut:
            await slice_model(directory, rank, peers)
        assert cut == []
    check_part(directory, hub, rank)
    assert hub.body_bytes() == 0


async def test_nodes_that_all_start_from_full_copies_keep_the_model_once(
    hub: FakeHub, tmp_path: Path
) -> None:
    nodes = [OtherNode(NODES[r], write_copy(tmp_path / NODES[r], hub)) for r in NODES]
    async with serving(*nodes) as peers, anyio.create_task_group() as group:
        for rank, node in enumerate(nodes):
            others_ = [peer for peer in peers if peer.node != node.name]
            group.start_soon(slice_model, node.directory, rank, others_)
    for rank, node in enumerate(nodes):
        check_part(node.directory, hub, rank)
        assert weights_in(node.directory) == OWN[rank]
    assert hub.body_bytes() == 0


async def test_what_stops_half_way_goes_on_from_there(
    hub: FakeHub, tmp_path: Path
) -> None:
    directory = write_copy(tmp_path / "models", hub)
    nodes = others(tmp_path, hub, 1, 2)
    one_by_one = DownloadSettings(
        idle_timeout=2, connect_timeout=2, metadata_timeout=2, parallel_files=1
    )
    original = slices.cut_blocks
    count = 0

    def failing(source: Path, cutting: slices.Cutting) -> Iterator[bytes]:
        nonlocal count
        count += 1
        blocks = original(source, cutting)
        yield next(blocks)
        if count > 2:
            raise OSError(5, "Input/output error")
        yield from blocks

    async with serving(*nodes) as peers:
        with (
            patch.object(slices, "cut_blocks", failing),
            pytest.raises(PermanentError),
        ):
            await slice_model(directory, 0, peers, settings=one_by_one)
        # Other ranks' files went first, each as soon as its part was done
        left = weights_in(directory)
        assert left >= OWN[0] and len(left) == 4
        manifest = store.read_manifest(directory)
        assert manifest is not None and not manifest.complete
        assert not slices.is_complete(
            directory, manifest.commit, manifest.files, part_of(0)
        )

        with counting_cuts() as cut:
            await slice_model(directory, 0, peers, settings=one_by_one)
        assert sorted(cut) == sorted(left)
    check_part(directory, hub, 0)
    assert weights_in(directory) == OWN[0]


@pytest.mark.parametrize("why", ["down", "hasn't it", "placement gone", "moved"])
async def test_a_file_stays_unless_its_owner_has_it(
    hub: FakeHub, tmp_path: Path, why: str
) -> None:
    directory = write_copy(tmp_path / "models", hub)
    one, two = others(tmp_path, hub, 1, 2)
    placements: list[dict[int, str] | None] = [NODES]
    if why == "hasn't it":
        for name in OWN[1] | OWN[2]:
            (one.directory / name).unlink(missing_ok=True)
            (two.directory / name).unlink(missing_ok=True)
    elif why == "placement gone":
        placements = [None]
    elif why == "moved":
        one.on_request = two.on_request = lambda: placements.append(None)
    async with serving(one, two) as peers:
        await slice_model(
            directory, 0, [] if why == "down" else peers, nodes=lambda: placements[-1]
        )
    check_part(directory, hub, 0)
    assert weights_in(directory) == set(WEIGHTS)


async def test_whole_files_stay_when_asked_to(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(slices.KEEP_SOURCES_VARIABLE, "1")
    directory = write_copy(tmp_path / "models", hub)
    nodes = others(tmp_path, hub, 1, 2)
    async with serving(*nodes) as peers:
        await slice_model(directory, 0, peers)
        check_part(directory, hub, 0)
        assert weights_in(directory) == set(WEIGHTS)
        assert store.is_complete(directory)
        # Without the variable the next run gives them up, and cuts nothing again
        monkeypatch.delenv(slices.KEEP_SOURCES_VARIABLE)
        with counting_cuts() as cut:
            await slice_model(directory, 0, peers)
    assert cut == []
    assert weights_in(directory) == OWN[0]


async def test_room_is_what_is_free_and_what_is_given_up(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = write_copy(tmp_path / "models", hub)
    nodes = others(tmp_path, hub, 1, 2)
    largest = max(len(content) for content in FILES.values())

    def room_for_one_file(_directory: Path) -> int:
        return largest

    monkeypatch.setattr(store, "free_bytes", room_for_one_file)
    async with serving(*nodes) as peers:
        monkeypatch.setenv(slices.KEEP_SOURCES_VARIABLE, "1")
        with pytest.raises(NotEnoughSpaceError, match=slices.KEEP_SOURCES_VARIABLE):
            await slice_model(directory, 0, peers)
        assert weights_in(directory) == set(WEIGHTS)
        monkeypatch.delenv(slices.KEEP_SOURCES_VARIABLE)
        await slice_model(directory, 0, peers)
    check_part(directory, hub, 0)
    assert weights_in(directory) == OWN[0]


# --- the coordinator --------------------------------------------------------------------------


def cluster(
    units: list[int] | None = UNITS,
    status: RunnerStatus | None = None,
    order: Mapping[int, str] = NODES,
) -> State:
    """The model placed on the three nodes, ``order`` naming each rank's; ``status`` is
    node2's runner's"""
    runners = {NodeId(name): RunnerId() for name in NODES.values()}
    instance = MlxRingInstance(
        instance_id=InstanceId(),
        shard_assignments=ShardAssignments(
            model_id=REPO,
            runner_to_shard={
                runners[NodeId(name)]: tensor(rank, units)
                for rank, name in order.items()
            },
            node_to_runner=runners,
        ),
        hosts_by_node={},
        ephemeral_port=1,
    )
    states: dict[RunnerId, RunnerStatus] = {r: RunnerReady() for r in runners.values()}
    if status is not None:
        states[runners[NodeId(NODES[2])]] = status
    return State(instances={instance.instance_id: instance}, runners=states)


@contextmanager
def models_in(models: Path, *, read_only: bool = False) -> Iterator[None]:
    with (
        patch.object(store, "EXO_MODELS_DIRS", () if read_only else (models,)),
        patch.object(store, "EXO_DEFAULT_MODELS_DIR", models),
        patch.object(
            store, "EXO_MODELS_READ_ONLY_DIRS", (models,) if read_only else ()
        ),
    ):
        yield


@dataclass
class Node:
    """Node 0's downloads"""

    peers: Sequence[Peer]
    state: State = field(default_factory=cluster)
    statuses: list[DownloadProgress] = field(default_factory=list[DownloadProgress])

    def coordinator(self) -> DownloadCoordinator:
        self.commands, receiver = channel[ForwarderDownloadCommand]()
        events, self.events = channel[Event]()
        return DownloadCoordinator(
            NodeId(NODES[0]),
            SETTINGS,
            download_command_receiver=receiver,
            event_sender=events,
            peers=lambda _: self.peers,
            cluster_state=lambda: self.state,
        )

    def _collect(self) -> None:
        self.statuses += [
            event.download_progress
            for event in self.events.collect()
            if isinstance(event, NodeDownloadProgress)
        ]

    async def download(self, shard: TensorShardMetadata) -> DownloadProgress:
        """Ask for the shard's files; the last status"""

        async def no_cards() -> list[ModelCard]:
            return []

        coordinator = self.coordinator()
        with patch.object(model_cards.card_cache, "list_all", no_cards):
            async with anyio.create_task_group() as group:
                group.start_soon(coordinator.run)
                self.statuses.clear()
                await self.commands.send(
                    ForwarderDownloadCommand(
                        origin=SystemId("test"),
                        command=StartDownload(
                            target_node_id=NodeId(NODES[0]), shard_metadata=shard
                        ),
                    )
                )
                with anyio.fail_after(20):
                    while not self.statuses or not isinstance(
                        self.statuses[-1], (DownloadCompleted, DownloadFailed)
                    ):
                        await anyio.sleep(0.02)
                        self._collect()
                group.cancel_scope.cancel()
        return self.statuses[-1]

    async def rescan(self) -> DownloadProgress | None:
        """What the node reports after a restart, once its first rescan is over"""
        self.statuses.clear()
        coordinator = self.coordinator()
        await coordinator._rescan(CARD, announce_idle=True)  # pyright: ignore[reportPrivateUsage]
        await coordinator._prune(REPO)  # pyright: ignore[reportPrivateUsage]
        self._collect()
        return self.statuses[-1] if self.statuses else None


async def test_a_download_ends_with_the_part_the_runner_loads(
    hub: FakeHub, tmp_path: Path
) -> None:
    models = tmp_path / "models"
    directory = write_copy(models, hub)
    async with serving(*others(tmp_path, hub, 1, 2)) as peers:
        with models_in(models):
            node = Node(peers)
            assert store.find_complete(REPO, CARD, tensor(0)) is None
            status = await node.download(tensor(0))
            assert isinstance(status, DownloadCompleted)
            assert status.shard_metadata == tensor(0)
            check_part(directory, hub, 0)
            assert weights_in(directory) == OWN[0]
            kept = slices.slices_dir(directory, commit_of(hub), part_of(0))
            assert build_model_path(REPO, tensor(0)) == kept
            # Configs and the vision tower are read without a shard
            assert build_model_path(REPO) == directory
            on_disk = [
                *(kept.glob("*.safetensors")),
                *(directory / name for name in {*OWN[0], VISION}),
                *(directory / name for name in (INDEX, "config.json")),
            ]
            assert status.total.in_bytes == sum(p.stat().st_size for p in on_disk)

            # After a restart the cluster hears of the same part: the master places by it
            again = await node.rescan()
            assert isinstance(again, DownloadCompleted)
            assert again.shard_metadata == tensor(0)
    assert hub.body_bytes() == 0


async def test_a_new_node_downloads_only_its_own_sources(
    hub: FakeHub, tmp_path: Path
) -> None:
    (tmp_path / "models").mkdir()
    async with serving(*others(tmp_path, hub, 1, 2)) as peers:
        with models_in(tmp_path / "models"):
            status = await Node(peers).download(tensor(0))
    assert isinstance(status, DownloadCompleted)
    directory = tmp_path / "models" / REPO.normalize()
    check_part(directory, hub, 0)
    assert weights_in(directory) == OWN[0]
    assert hub.body_bytes(path="model-*") == sum(len(FILES[n]) for n in OWN[0])


async def test_other_units_make_another_part_and_delete_the_old(
    hub: FakeHub, tmp_path: Path
) -> None:
    models, units = tmp_path / "models", [2, 2, 2]
    directory = write_copy(models, hub)
    nodes = [OtherNode(NODES[r], write_copy(tmp_path / NODES[r], hub)) for r in (1, 2)]
    async with serving(*nodes) as peers:
        with models_in(models):
            node = Node(peers)
            assert isinstance(await node.download(tensor(0)), DownloadCompleted)
            node.state = cluster(units)
            status = await node.download(tensor(0, units))
    assert isinstance(status, DownloadCompleted)
    assert status.shard_metadata == tensor(0, units)
    kept = slices.slices_dir(directory, commit_of(hub), part_of(0, units))
    assert list((directory / slices.SLICES_DIR).iterdir()) == [kept]


async def test_a_node_with_another_rank_keeps_its_sources_until_their_owner_has_them(
    hub: FakeHub, tmp_path: Path
) -> None:
    models = tmp_path / "models"
    directory = write_copy(models, hub, OWN[0])
    one, two = others(tmp_path, hub, 1, 2)
    async with serving(one, two) as peers:
        with models_in(models):
            node = Node(peers)
            assert isinstance(await node.download(tensor(0)), DownloadCompleted)
            # The same nodes in another order: node0 is rank 2 now, and node1 rank 0
            node.state = cluster(order={0: "node1", 1: "node2", 2: "node0"})
            assert isinstance(await node.download(tensor(2)), DownloadCompleted)
            check_part(directory, hub, 2)
            assert weights_in(directory) == OWN[0] | OWN[2]
            kept = slices.slices_dir(directory, commit_of(hub), part_of(2))
            assert list((directory / slices.SLICES_DIR).iterdir()) == [kept]

            # node1 has its new sources: node0 gives them up
            write_copy(tmp_path / "node1", hub, OWN[0] | OWN[1])
            await node.rescan()
            check_part(directory, hub, 2)
            assert weights_in(directory) == OWN[2]
    assert hub.body_bytes() == 0


async def test_a_read_only_copy_is_used_whole(hub: FakeHub, tmp_path: Path) -> None:
    directory = write_copy(tmp_path / "models", hub)
    with models_in(tmp_path / "models", read_only=True):
        status = await Node([]).download(tensor(0))
        assert isinstance(status, DownloadCompleted)
        assert build_model_path(REPO, tensor(0)) == directory
    assert weights_in(directory) == set(WEIGHTS)
    assert not (directory / slices.SLICES_DIR).exists()


@pytest.mark.parametrize("case", ["", "keep", "starting", "no part"])
async def test_a_rescan_gives_up_the_files_that_were_left(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    models = tmp_path / "models"
    directory = write_copy(models, hub)
    async with serving(*others(tmp_path, hub, 1, 2)) as peers:
        if case != "no part":
            await slice_model(directory, 0, [])  # nobody answered
        assert weights_in(directory) == set(WEIGHTS)
        if case == "keep":
            monkeypatch.setenv(slices.KEEP_SOURCES_VARIABLE, "1")
        state = cluster(status=RunnerLoading() if case == "starting" else None)
        with models_in(models):
            status = await Node(peers, state).rescan()
    assert weights_in(directory) == (OWN[0] if case == "" else set(WEIGHTS))
    assert isinstance(status, DownloadCompleted)
    if case == "":
        assert status.shard_metadata == tensor(0)


# --- which files do for which shard ------------------------------------------------------------


def test_a_part_is_of_use_to_its_own_rank_only(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = whole_model_shard(CARD)
    layers = PipelineShardMetadata(
        model_card=CARD,
        device_rank=0,
        world_size=2,
        start_layer=0,
        end_layer=3,
        n_layers=6,
    )
    assert covers(tensor(0), tensor(0))
    assert not covers(tensor(0), tensor(1))
    assert not covers(tensor(0), tensor(0, [2, 2, 2]))
    assert not covers(tensor(0), layers)
    assert not covers(tensor(0), whole)
    assert not covers(tensor(0), tensor(0, None))
    # A full copy does, but the node then makes its part of it
    assert not covers(whole, tensor(0))
    assert covers(whole, tensor(0, None))
    monkeypatch.delenv("EXO_PER_NODE_DOWNLOAD")
    assert covers(whole, tensor(0)) and covers(tensor(0), tensor(1))


# --- the route -----------------------------------------------------------------------------------


def test_the_route_cuts_for_the_clusters_nodes_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeHub()
    fake.add_repo(FakeRepo(str(REPO), FILES))
    write_copy(tmp_path, fake, OWN[0])
    app = FastAPI()
    ClusterRoutes(state=State, host=None).add_to(app)
    client = TestClient(app)
    here, elsewhere = sorted(OWN[0])[0], sorted(OWN[1])[0]
    query = {
        "repo": str(REPO),
        "commit": commit_of(fake),
        "path": here,
        "family": "kimi_k31",
        "version": str(part_of(0).table.version),
        "units": "3,2,1",
        "rank": "1",
    }

    def member(_state: State, _address: str | None) -> bool:
        return True

    with models_in(tmp_path):
        assert client.get(MODEL_SLICE_PATH, params=query).status_code == 403
        monkeypatch.setattr(cluster_routes, "is_member_address", member)
        response = client.get(MODEL_SLICE_PATH, params=query)
        assert response.status_code == 200
        cutting = slices.plan_cutting(tmp_path / REPO.normalize() / here, part_of(1))
        assert response.headers["X-Slice-Size"] == str(cutting.size)
        assert response.content == b"".join(
            slice_transfer.frames(tmp_path / REPO.normalize() / here, cutting)
        )
        for change in (
            {"path": elsewhere},
            {"path": "config.json"},
            {"path": "../" + here},
            {"commit": "other"},
            {"family": "llama"},
            {"version": "999"},
            {"units": "3,2,2"},
            {"units": "3,0,1"},
            {"units": "x"},
            {"rank": "3"},
            {"rank": "-1"},
        ):
            answer = client.get(MODEL_SLICE_PATH, params={**query, **change})
            assert answer.status_code == 404, change
