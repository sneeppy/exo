"""Model files from the cluster's other nodes, before Hugging Face.

Every node serves the files it holds under their final names (a download renames a file
into place only once its hash matched) to the other nodes of the cluster, on the API's port
(exo.api.cluster_routes). A download asks the other nodes for each file before Hugging Face,
and for the commit and file list before resolving one, so the nodes of a cluster download
the same commit and a model already on one node reaches the others over the fastest link
between them. The downloader checks every file's hash, whoever sent it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

import aiohttp
from loguru import logger
from pydantic import ValidationError

from exo.download import store
from exo.download.hub import RepoFile, Source, is_safe_path, new_session
from exo.download.slices import Layout
from exo.download.store import Manifest
from exo.shared import serving
from exo.shared.types.common import ModelId, NodeId
from exo.shared.types.state import State
from exo.shared.types.worker.downloads import DownloadCompleted, DownloadOngoing

MODEL_FILE_PATH: Final = "/_exo/model-file"
MODEL_MANIFEST_PATH: Final = "/_exo/model-manifest"
MODEL_SLICE_PATH: Final = "/_exo/model-slice"
# A node that doesn't answer is skipped for the next one, or for Hugging Face, quickly
PEER_CONNECT_TIMEOUT: Final = 2.0
PEER_IDLE_TIMEOUT: Final = 15.0
PEER_MANIFEST_TIMEOUT: Final = 10.0


@dataclass(frozen=True)
class Peer:
    """Another node of the cluster: its id and the base URLs of its API, best first"""

    node: str
    urls: tuple[str, ...]


# --- the serving node ----------------------------------------------------------------


def local_file(repo: ModelId, commit: str, path: str) -> Path | None:
    """This node's verified copy of ``path`` of ``repo`` at ``commit``: a file under its
    final name, listed with that size in the manifest of a dir pinned to that commit."""
    if not is_safe_path(path):
        return None
    for model_dir in store.candidates(repo):
        manifest = store.read_manifest(model_dir)
        if manifest is None or manifest.commit != commit:
            continue
        listed = next((f for f in manifest.files if f.path == path), None)
        if listed is not None and store.file_size(model_dir / path) == listed.size:
            return model_dir / path
    return None


def local_manifest(repo: ModelId) -> Manifest | None:
    """The commit and files this node downloads (or downloaded) of ``repo``: a complete
    copy's first."""
    manifests = [
        manifest
        for model_dir in store.candidates(repo)
        if (manifest := store.read_manifest(model_dir)) is not None
    ]
    return next((m for m in manifests if m.complete), next(iter(manifests), None))


# --- which nodes to ask ------------------------------------------------------------


def cluster_peers(
    state: State,
    node_id: NodeId,
    model_id: ModelId,
    api_port: int,
    reachable: Callable[[NodeId], bool],
) -> list[Peer]:
    """The other nodes this node reaches, those that have the model first, then those
    downloading it, then the rest (files of an earlier placement may still be there)."""

    def rank(node: NodeId) -> int:
        statuses = [
            status
            for status in state.downloads.get(node, ())
            if status.shard_metadata.model_card.model_id == model_id
        ]
        if any(isinstance(status, DownloadCompleted) for status in statuses):
            return 0
        if any(isinstance(status, DownloadOngoing) for status in statuses):
            return 1
        return 2

    nodes = sorted(
        (
            node
            for node in state.topology.list_nodes()
            if node != node_id and reachable(node)
        ),
        key=rank,
    )
    peers: list[Peer] = []
    for node in nodes:
        urls = serving.node_urls(
            state, node_id, node, api_port, priority=serving.BULK_ADDRESS_PRIORITY
        )
        if urls:
            peers.append(Peer(str(node), tuple(urls)))
    return peers


# --- the downloading node ------------------------------------------------------------


@final
class PeerHub:
    """A :class:`~exo.download.hub.Source` that asks the cluster's other nodes before
    ``hub``. Its own session: no Hugging Face token or proxy for requests to other nodes."""

    def __init__(
        self,
        hub: Source,
        peers: Callable[[], Sequence[Peer]],
        session: aiohttp.ClientSession,
    ) -> None:
        self._hub = hub
        self._peers = peers
        self._session = session
        # which node sent the copy of each file being fetched, and the copies that were bad
        self._sources: dict[tuple[str, str], str] = {}
        self._distrusted: set[tuple[str, str, str]] = set()

    @classmethod
    @asynccontextmanager
    async def connect(
        cls, hub: Source, peers: Callable[[], Sequence[Peer]]
    ) -> AsyncIterator[PeerHub]:
        async with new_session(
            connect_timeout=PEER_CONNECT_TIMEOUT, idle_timeout=PEER_IDLE_TIMEOUT
        ) as session:
            yield cls(hub, peers, session)

    def peers(self) -> Sequence[Peer]:
        return self._peers()

    @asynccontextmanager
    async def open_slice(
        self, peer: Peer, repo: ModelId, commit: str, path: str, part: Layout
    ) -> AsyncIterator[aiohttp.ClientResponse | None]:
        """``part`` of a weight file, cut by ``peer`` (exo.download.slice_transfer). None if
        that node hasn't the file, or doesn't answer."""
        params = {
            "repo": str(repo),
            "commit": commit,
            "path": path,
            "family": part.family,
            "version": str(part.table.version),
            "units": ",".join(str(unit) for unit in part.units),
            "rank": str(part.rank),
        }
        for url in peer.urls:
            try:
                response = await self._session.get(
                    f"{url}{MODEL_SLICE_PATH}",
                    params=params,
                    headers={"Accept-Encoding": "identity"},
                )
            except (aiohttp.ClientError, TimeoutError, OSError):
                continue
            try:
                if response.status == 200:
                    yield response
                    return
            finally:
                response.release()
            if response.status == 404:
                break  # the node answered: it hasn't the file
        yield None

    async def resolve_commit(self, repo: ModelId, revision: str = "main") -> str:
        return await self._hub.resolve_commit(repo, revision)

    async def list_files(self, repo: ModelId, commit: str) -> list[RepoFile]:
        return await self._hub.list_files(repo, commit)

    @asynccontextmanager
    async def open(
        self, repo: ModelId, revision: str, path: str, offset: int = 0
    ) -> AsyncIterator[aiohttp.ClientResponse]:
        """The file from the first node that has it, else from ``hub``"""
        key = (str(repo), path)
        for peer in self._peers():
            if (*key, peer.node) in self._distrusted:
                continue
            response = await self._file_from(peer, repo, revision, path, offset)
            if response is None:
                continue
            self._sources[key] = peer.node
            logger.debug(f"Fetching {repo}/{path} from {peer.node} at {offset}")
            try:
                yield response
            finally:
                response.release()
            return
        self._sources.pop(key, None)
        async with self._hub.open(repo, revision, path, offset) as response:
            yield response

    async def _file_from(
        self, peer: Peer, repo: ModelId, revision: str, path: str, offset: int
    ) -> aiohttp.ClientResponse | None:
        headers = {"Accept-Encoding": "identity"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        params = {"repo": str(repo), "commit": revision, "path": path}
        for url in peer.urls:
            try:
                response = await self._session.get(
                    f"{url}{MODEL_FILE_PATH}", params=params, headers=headers
                )
            except (aiohttp.ClientError, TimeoutError, OSError):
                continue
            if response.status in (200, 206):
                return response
            response.release()
            if response.status == 404:
                return None  # the node answered: it hasn't the file
        return None

    async def holds(
        self, peer: Peer, repo: ModelId, commit: str, file: RepoFile
    ) -> bool:
        """Whether ``peer`` has its own verified copy of ``file`` at ``commit``: it hands out
        no other (see :func:`local_file`). Asks for the last byte only."""
        if file.size <= 0:
            return False
        response = await self._file_from(peer, repo, commit, file.path, file.size - 1)
        if response is None:
            return False
        try:
            return response.status == 206 and response.headers.get(
                "Content-Range", ""
            ).endswith(f"/{file.size}")
        finally:
            response.release()

    async def peer_manifest(self, repo: ModelId) -> tuple[str, list[RepoFile]] | None:
        """The commit and files of the first node that downloads ``repo``"""
        for peer in self._peers():
            manifest = await self._manifest_from(peer, repo)
            if manifest is not None:
                logger.info(
                    f"{repo}: downloading commit {manifest.commit}, as {peer.node} does"
                )
                return manifest.commit, list(manifest.files)
        return await self._hub.peer_manifest(repo)

    async def _manifest_from(self, peer: Peer, repo: ModelId) -> Manifest | None:
        for url in peer.urls:
            try:
                async with (
                    asyncio.timeout(PEER_MANIFEST_TIMEOUT),
                    self._session.get(
                        f"{url}{MODEL_MANIFEST_PATH}", params={"repo": str(repo)}
                    ) as response,
                ):
                    if response.status == 404:
                        return None
                    if response.status != 200:
                        continue
                    manifest = Manifest.model_validate_json(await response.read())
            except (aiohttp.ClientError, TimeoutError, OSError, ValidationError):
                continue
            return manifest if manifest.repo == str(repo) else None
        return None

    def distrust(self, repo: ModelId, path: str) -> bool:
        """Don't ask the node that sent the last copy of ``path`` for it again. Whether
        that copy came from another node."""
        node = self._sources.pop((str(repo), path), None)
        if node is None:
            return self._hub.distrust(repo, path)
        logger.warning(f"{repo}/{path} from {node} failed its hash check")
        self._distrusted.add((str(repo), path, node))
        return True
