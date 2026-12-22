"""Model files from the cluster's other nodes: what a node hands out, and a download that
asks the other nodes before Hugging Face."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI
from fastapi.testclient import TestClient

from exo.api import cluster_routes
from exo.api.cluster_routes import ClusterRoutes
from exo.download import peers, store, transfer
from exo.download.hub import Hub, RepoFile
from exo.download.peers import MODEL_FILE_PATH, MODEL_MANIFEST_PATH, Peer, PeerHub
from exo.download.store import Manifest
from exo.download.tests.fake_hub import FakeHub, FakeRepo, model_repo_files
from exo.download.tests.harness import card_for
from exo.download.transfer import DownloadSettings, Locks, Progress
from exo.shared.types.common import ModelId
from exo.shared.types.state import State

REPO = ModelId("fake-org/tiny")
SHARD1 = "model-00001-of-00002.safetensors"
SHARD2 = "model-00002-of-00002.safetensors"
SETTINGS = DownloadSettings(
    idle_timeout=2,
    connect_timeout=2,
    metadata_timeout=2,
    retry_base=0.01,
    retry_cap=0.05,
)
DEAD = Peer("dead", ("http://127.0.0.1:1",))


@contextmanager
def models_in(*directories: Path) -> Iterator[None]:
    with (
        patch.object(store, "EXO_MODELS_DIRS", directories),
        patch.object(store, "EXO_DEFAULT_MODELS_DIR", directories[0]),
        patch.object(store, "EXO_MODELS_READ_ONLY_DIRS", ()),
    ):
        yield


@pytest.fixture
async def hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[FakeHub]:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    for key in ("HF_TOKEN", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(key, raising=False)
    async with FakeHub() as fake:
        monkeypatch.setenv("HF_ENDPOINT", fake.url)
        fake.add_repo(FakeRepo(str(REPO), model_repo_files(str(REPO))))
        yield fake


def repo_of(hub: FakeHub) -> FakeRepo:
    return hub.repos[str(REPO)]


def nothing_reserved(_repo: ModelId) -> dict[Path, int]:
    return {}


async def download_into(
    models_dir: Path, hub: FakeHub, peer_list: Sequence[Peer] = ()
) -> Path:
    """Download the whole model into ``models_dir``, asking ``peer_list`` first"""
    card = card_for(repo_of(hub))
    progress = Progress()
    locks = Locks()
    async with (
        Hub.connect(
            connect_timeout=2, idle_timeout=2, metadata_timeout=2
        ) as huggingface,
        PeerHub.connect(huggingface, lambda: peer_list) as source,
    ):
        with models_in(models_dir):
            parts = await transfer.plan(
                source, card, progress, locks, nothing_reserved, settings=SETTINGS
            )
            await transfer.download(source, parts, progress, SETTINGS, locks)
    return parts[0].model_dir


@asynccontextmanager
async def peer_serving(
    models_dir: Path,
) -> AsyncIterator[tuple[Peer, list[dict[str, str]]]]:
    """Another node handing out the files of ``models_dir``, and the headers it was sent"""
    seen: list[dict[str, str]] = []

    async def model_file(request: web.Request) -> web.StreamResponse:
        seen.append(dict(request.headers))
        query = request.query
        with models_in(models_dir):
            found = peers.local_file(
                ModelId(query["repo"]), query["commit"], query["path"]
            )
        return web.Response(status=404) if found is None else web.FileResponse(found)

    async def model_manifest(request: web.Request) -> web.StreamResponse:
        seen.append(dict(request.headers))
        with models_in(models_dir):
            manifest = peers.local_manifest(ModelId(request.query["repo"]))
        if manifest is None:
            return web.Response(status=404)
        return web.Response(
            body=manifest.model_dump_json(), content_type="application/json"
        )

    app = web.Application()
    app.router.add_get(MODEL_FILE_PATH, model_file)
    app.router.add_get(MODEL_MANIFEST_PATH, model_manifest)
    async with TestServer(app) as server:
        yield Peer(str(models_dir), (f"http://127.0.0.1:{server.port}",)), seen


def write_model_dir(
    model_dir: Path, files: dict[str, bytes], *, commit: str, complete: bool
) -> None:
    model_dir.mkdir(parents=True)
    for path, content in files.items():
        (model_dir / path).write_bytes(content)
    store.write_manifest(
        model_dir,
        Manifest(
            repo=str(REPO),
            commit=commit,
            files=[RepoFile(path=p, size=4) for p in ("a.bin", "b.bin", "c.bin")],
            complete=complete,
        ),
    )


# --- what a node hands out -----------------------------------------------------------


def test_only_verified_copies_of_the_pinned_commit_are_handed_out(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models" / REPO.normalize()
    write_model_dir(
        model_dir,
        {"a.bin": b"aaaa", "b.bin": b"bbb", "c.bin.partial": b"cc", "d.bin": b"dddd"},
        commit="c1",
        complete=False,
    )
    with models_in(tmp_path / "models"):
        assert peers.local_file(REPO, "c1", "a.bin") == model_dir / "a.bin"
        assert peers.local_file(REPO, "c2", "a.bin") is None  # another commit
        assert peers.local_file(REPO, "c1", "b.bin") is None  # not its listed size
        assert peers.local_file(REPO, "c1", "c.bin") is None  # only a .partial
        assert peers.local_file(REPO, "c1", "d.bin") is None  # not in the manifest
        assert peers.local_file(REPO, "c1", "../a.bin") is None


def test_a_complete_copys_manifest_comes_first(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    write_model_dir(first / REPO.normalize(), {}, commit="partial", complete=False)
    write_model_dir(second / REPO.normalize(), {}, commit="whole", complete=True)
    with models_in(first, second):
        manifest = peers.local_manifest(REPO)
    assert manifest is not None and manifest.commit == "whole"
    with models_in(tmp_path / "none"):
        assert peers.local_manifest(REPO) is None


# --- a download asking the other nodes first -----------------------------------------


async def test_a_model_on_another_node_comes_from_it(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer_dir = await download_into(tmp_path / "peer", hub)
    hub.requests.clear()
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    (tmp_path / "empty").mkdir()
    async with (
        peer_serving(tmp_path / "empty") as (empty, _),
        peer_serving(tmp_path / "peer") as (full, seen),
    ):
        node_dir = await download_into(tmp_path / "node", hub, [DEAD, empty, full])
    # the commit, the file list and every byte came from the other node
    assert hub.count(kind="revision") == 0
    assert hub.count(kind="tree") == 0
    assert hub.body_bytes() == 0
    for path, blob in repo_of(hub).main.files.items():
        assert (node_dir / path).read_bytes() == blob.content
    assert store.read_manifest(node_dir) == store.read_manifest(peer_dir)
    assert seen and all("Authorization" not in headers for headers in seen)


async def test_a_bad_copy_on_another_node_comes_from_hugging_face(
    hub: FakeHub, tmp_path: Path
) -> None:
    peer_dir = await download_into(tmp_path / "peer", hub)
    shard = peer_dir / SHARD1
    data = bytearray(shard.read_bytes())
    data[100] ^= 0xFF
    shard.write_bytes(bytes(data))
    hub.requests.clear()
    async with peer_serving(tmp_path / "peer") as (full, _):
        node_dir = await download_into(tmp_path / "node", hub, [full])
    content = repo_of(hub).main.files[SHARD1].content
    assert (node_dir / SHARD1).read_bytes() == content
    assert hub.body_bytes(path=SHARD1) == len(content)
    assert hub.body_bytes(path=SHARD2) == 0


async def test_no_other_node_has_it(hub: FakeHub, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    async with peer_serving(tmp_path / "empty") as (empty, _):
        node_dir = await download_into(tmp_path / "node", hub, [DEAD, empty])
    assert hub.count(kind="revision") == 1
    for path, blob in repo_of(hub).main.files.items():
        assert (node_dir / path).read_bytes() == blob.content
    assert hub.body_bytes() == sum(b.size for b in repo_of(hub).main.files.values())


async def test_a_file_resumes_from_another_node(hub: FakeHub, tmp_path: Path) -> None:
    await download_into(tmp_path / "peer", hub)
    commit = repo_of(hub).main.sha
    content = repo_of(hub).main.files[SHARD1].content
    hub.requests.clear()
    async with (
        peer_serving(tmp_path / "peer") as (full, _),
        Hub.connect(
            connect_timeout=2, idle_timeout=2, metadata_timeout=2
        ) as huggingface,
        PeerHub.connect(huggingface, lambda: [full]) as source,
        source.open(REPO, commit, SHARD1, 1000) as response,
    ):
        assert response.status == 206
        assert await response.read() == content[1000:]
    assert hub.body_bytes() == 0


# --- the routes ----------------------------------------------------------------------


def any_address(_state: State, _address: str | None) -> bool:
    return True


def test_routes_are_for_the_clusters_nodes_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models" / REPO.normalize()
    write_model_dir(model_dir, {"a.bin": b"abcd"}, commit="c1", complete=False)
    app = FastAPI()
    ClusterRoutes(state=State, host=None).add_to(app)
    client = TestClient(app)
    file_query = {"repo": str(REPO), "commit": "c1", "path": "a.bin"}
    with models_in(tmp_path / "models"):
        assert client.get(MODEL_FILE_PATH, params=file_query).status_code == 403
        assert (
            client.get(MODEL_MANIFEST_PATH, params={"repo": str(REPO)}).status_code
            == 403
        )

        monkeypatch.setattr(cluster_routes, "is_member_address", any_address)
        ranged = client.get(
            MODEL_FILE_PATH, params=file_query, headers={"Range": "bytes=1-"}
        )
        assert ranged.status_code == 206
        assert ranged.content == b"bcd"
        missing = client.get(MODEL_FILE_PATH, params={**file_query, "path": "b.bin"})
        assert missing.status_code == 404
        manifest = client.get(MODEL_MANIFEST_PATH, params={"repo": str(REPO)})
        assert manifest.status_code == 200
        assert Manifest.model_validate_json(manifest.content).commit == "c1"
        other = client.get(MODEL_MANIFEST_PATH, params={"repo": "fake-org/other"})
        assert other.status_code == 404
