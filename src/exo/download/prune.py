"""Which weight files a node can give up once a pipeline's layers have moved.

With ``EXO_PER_NODE_DOWNLOAD`` a node downloads only the files of its own layers. When a new
placement moves layers to another node, that node fetches their files from this one, which
would keep a copy nothing uses. The same goes for a tensor placement whose nodes keep only
their part of the files (exo.download.slices): each whole file is then one node's to keep.
A file is surplus here only if every instance of the model is running, no instance on this
node needs the file, and a placement gives it to another node.
The node that needs a file never finds it surplus, so its copy stays; the caller also asks
that node for the file before deleting this one (:func:`confirmed`).

Nothing here deletes a file without a manifest: its commit isn't known.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from exo.download import shard_files, slices, store
from exo.download.hub import RepoFile
from exo.download.peers import Peer, PeerHub
from exo.download.store import Manifest
from exo.shared.types.common import ModelId, NodeId
from exo.shared.types.state import State
from exo.shared.types.worker.runners import RunnerReady, RunnerRunning
from exo.shared.types.worker.shards import PipelineShardMetadata, ShardMetadata


@dataclass(frozen=True)
class Placement:
    """Where the running instances of a model need its files."""

    # This node's shards, and the other nodes'
    here: tuple[ShardMetadata, ...]
    elsewhere: Mapping[NodeId, tuple[ShardMetadata, ...]]


def settled_placement(
    state: State, node_id: NodeId, model_id: ModelId
) -> Placement | None:
    """The model's placement, if this node runs a part of it and every runner of every
    instance of it is up. While one still starts, it may need files from any node."""
    if not shard_files.enabled():
        return None
    here: list[ShardMetadata] = []
    elsewhere: dict[NodeId, tuple[ShardMetadata, ...]] = {}
    for instance in state.instances.values():
        assignments = instance.shard_assignments
        if assignments.model_id != model_id:
            continue
        for node, runner_id in assignments.node_to_runner.items():
            if not isinstance(
                state.runners.get(runner_id), (RunnerReady, RunnerRunning)
            ):
                return None
            shard = assignments.runner_to_shard[runner_id]
            if node == node_id:
                here.append(shard)
            else:
                elsewhere[node] = (*elsewhere.get(node, ()), shard)
    # A whole shard needs every file, and so does a tensor one that isn't split by units
    if not here or not all(
        shard_files.is_partial(shard) or slices.layout_of(shard) is not None
        for shard in here
    ):
        return None
    return Placement(tuple(here), elsewhere)


def surplus_files(
    model_dir: Path, manifest: Manifest, placement: Placement
) -> dict[RepoFile, tuple[NodeId, ...]]:
    """The files in ``model_dir`` no shard here needs, with the nodes that need each.

    Without a readable index every file counts as needed, so nothing is surplus.
    """
    needed_here: set[str] = set()
    for shard in placement.here:
        part = slices.layout_of(shard)
        if part is not None and (
            slices.keep_sources()
            or not slices.is_complete(model_dir, manifest.commit, manifest.files, part)
        ):
            return {}  # they are to stay, or it runs from the whole files
        needed_here |= _paths(model_dir, manifest.files, [shard])
    owners: dict[str, list[NodeId]] = {}
    for node, shards in placement.elsewhere.items():
        # Only these are assigned particular files
        assigned = [
            s
            for s in shards
            if isinstance(s, PipelineShardMetadata) or slices.layout_of(s) is not None
        ]
        for path in _paths(model_dir, manifest.files, assigned):
            owners.setdefault(path, []).append(node)
    return {
        file: tuple(owners[file.path])
        for file in manifest.files
        if file.path not in needed_here
        and file.path in owners
        and store.file_size(model_dir / file.path) == file.size
    }


def _paths(
    model_dir: Path, files: list[RepoFile], shards: Iterable[ShardMetadata]
) -> set[str]:
    paths: set[str] = set()
    for shard in shards:
        part = slices.layout_of(shard)
        kept = None if part is None else slices.sources(model_dir, files, part)
        if kept is None:
            kept = shard_files.needed_files(model_dir, files, shard)
        paths |= {file.path for file in kept}
    return paths


def slicing_nodes(
    state: State, node_id: NodeId, model_id: ModelId, part: slices.Layout
) -> dict[int, NodeId] | None:
    """The node of each rank of the instance this node makes ``part`` for. None if there is no
    such instance, or this node also needs the model's files for another one."""
    nodes: dict[int, NodeId] | None = None
    for instance in state.instances.values():
        assignments = instance.shard_assignments
        runner = assignments.node_to_runner.get(node_id)
        if assignments.model_id != model_id or runner is None:
            continue
        if nodes is not None or (
            slices.layout_of(assignments.runner_to_shard[runner]) != part
        ):
            return None
        nodes = {
            assignments.runner_to_shard[r].device_rank: node
            for node, r in assignments.node_to_runner.items()
        }
    return nodes


async def confirmed(
    hub: PeerHub,
    peers: Sequence[Peer],
    repo: ModelId,
    commit: str,
    surplus: Mapping[RepoFile, tuple[NodeId, ...]],
) -> list[RepoFile]:
    """The surplus files a node that needs them says it holds, at this commit and size."""
    by_node = {peer.node: peer for peer in peers}
    held: list[RepoFile] = []
    for file, owners in surplus.items():
        for owner in owners:
            peer = by_node.get(str(owner))
            if peer is not None and await hub.holds(peer, repo, commit, file):
                held.append(file)
                break
    return held


def remove(model_dir: Path, manifest: Manifest, files: Iterable[RepoFile]) -> int:
    """Delete ``files``; returns the bytes freed (blocking).

    The manifest stops saying the copy is complete first, so a crash half way leaves a
    partial copy that says so."""
    if manifest.complete:
        store.write_manifest(model_dir, manifest.model_copy(update={"complete": False}))
    freed = 0
    for file in files:
        (model_dir / file.path).unlink(missing_ok=True)
        freed += file.size
    return freed
