"""Making a tensor parallel rank's part of a model's weight files (exo.download.slices).

Each file's part is cut from the file where that is here. Otherwise another node cuts it and
sends it (``/_exo/model-slice``) in blocks with their SHA-256: Hugging Face has hashes of whole
files only. A file whose owner is still downloading it is waited for; one that no node has is
fetched whole, cut and deleted.

A node that starts from a full copy hasn't room for its part besides, so files that belong to
other ranks go first, and each is deleted once its part is on disk and its owner has said it
holds the file. A part is smaller than its file, so that only ever frees space. Every finished
file is recorded: whatever stops this, the next try goes on from there.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast, final

import aiohttp
import anyio
from anyio import to_thread
from loguru import logger

from exo.download import prune, slices, store, transfer
from exo.download.hub import PermanentError, RepoFile, Source, is_safe_path
from exo.download.peers import PeerHub, local_file
from exo.download.slices import (
    KEEP_SOURCES_VARIABLE,
    Cutting,
    Layout,
    SliceError,
    keep_sources,
)
from exo.download.store import PARTIAL_SUFFIX, Manifest, NotEnoughSpaceError
from exo.download.transfer import DownloadSettings, FileProgress, Locks, Progress
from exo.shared.types.common import ModelId

_FRAME: Final = struct.Struct(">I32s")
# Larger than any block a node sends
_MAX_FRAME: Final = 256 << 20


# --- the node that sends -----------------------------------------------------------------


def local_cutting(
    repo: ModelId, commit: str, path: str, part: Layout
) -> tuple[Path, Cutting] | None:
    """This node's copy of a weight file, and where ``part`` is in it (blocking)."""
    source = local_file(repo, commit, path)
    if source is None or not path.endswith(".safetensors"):
        return None
    try:
        return source, slices.plan_cutting(source, part)
    except (OSError, SliceError) as error:
        logger.warning(f"Can't cut a part of {repo}/{path}: {error}")
        return None


def frames(source: Path, cutting: Cutting) -> Iterator[bytes]:
    """The part in blocks, each after its length and hash. The last one is empty, with the
    hash of the whole part: without it the part isn't all there (blocking)."""
    whole = hashlib.sha256()
    for block in slices.cut_blocks(source, cutting):
        whole.update(block)
        yield _FRAME.pack(len(block), hashlib.sha256(block).digest())
        yield block
    yield _FRAME.pack(0, whole.digest())


# --- the node that receives --------------------------------------------------------------


class BadSliceError(Exception):
    """Another node sent something that isn't what it hashed."""


async def read_frames(content: aiohttp.StreamReader) -> AsyncIterator[bytes]:
    """The verified blocks of :func:`frames`."""
    whole = hashlib.sha256()
    while True:
        try:
            head = _FRAME.unpack(await content.readexactly(_FRAME.size))
            length, digest = cast(tuple[int, bytes], head)
            if length > _MAX_FRAME:
                raise BadSliceError("a block is too long")
            block = await content.readexactly(length)
        except EOFError as error:  # asyncio.IncompleteReadError
            raise BadSliceError("it was cut off") from error
        if length == 0:
            if whole.digest() != digest:
                raise BadSliceError("the hash of the whole part is wrong")
            return
        if hashlib.sha256(block).digest() != digest:
            raise BadSliceError("the hash of a block is wrong")
        whole.update(block)
        yield block


# --- making the part --------------------------------------------------------------------


@dataclass
class Cluster:
    """What a node that makes its part has to know of the others."""

    # The node of each rank, while this placement stands; None once it doesn't. Nothing is
    # deleted then.
    nodes: Callable[[], dict[int, str] | None] = lambda: None
    # Whether that node is downloading the files it keeps for this placement
    downloading: Callable[[str], bool] = lambda _node: False


@final
@dataclass
class Slicer:
    """Makes one part of one model, in ``model_dir``. Hold the dir's lock while it runs."""

    hub: Source
    repo: ModelId
    model_dir: Path
    manifest: Manifest
    part: Layout
    progress: Progress
    settings: DownloadSettings
    locks: Locks
    cluster: Cluster = field(default_factory=Cluster)

    _split: list[RepoFile] = field(init=False, default_factory=list[RepoFile])
    _owner: dict[str, int] = field(init=False, default_factory=dict[str, int])
    _done: dict[str, int] = field(init=False, default_factory=dict[str, int])
    # (node, path) of parts that arrived broken
    _bad: set[tuple[str, str]] = field(init=False, default_factory=set[tuple[str, str]])
    _recording: anyio.Lock = field(init=False, default_factory=anyio.Lock)

    @property
    def directory(self) -> Path:
        return slices.slices_dir(self.model_dir, self.manifest.commit, self.part)

    async def _io[*A, R](self, func: Callable[[*A], R], *args: *A) -> R:
        return await to_thread.run_sync(func, *args, limiter=self.locks.io)

    async def run(self) -> None:
        """Make what is missing of the part, giving up files other nodes keep as it goes."""
        try:
            try:
                await self._run()
            except BaseExceptionGroup as group:
                raise transfer.first_error(group) from None
        except OSError as error:
            raise PermanentError(
                transfer.disk_error_message(error, f"splitting {self.repo}")
            ) from error

    async def _run(self) -> None:
        here = await self._io(self._prepare)
        pending = [f for f in self._split if f.path not in self._done]
        for file in self._split:
            size = self._done.get(file.path)
            self.progress.files[_key(file)] = FileProgress(
                size=self.part.estimate(file) if size is None else size,
                downloaded=size or 0,
                done=size is not None,
            )
        await self._check_space(pending, here)

        # Other ranks' files that are here first: each makes room for the next
        def order(file: RepoFile) -> int:
            if file.path not in here:
                return 2
            return 1 if self._is_mine(file) else 0

        slots = anyio.Semaphore(self.settings.parallel_files)
        async with anyio.create_task_group() as group:
            for file in sorted(pending, key=order):
                if file.path in here:
                    group.start_soon(self._cut_here, file, slots)
                else:
                    group.start_soon(self._get, file, slots)
        # ... and those whose part was there already, or whose owner didn't answer before
        async with anyio.create_task_group() as group:
            for file in self._split:
                group.start_soon(self._give_up_later, file, slots)
        await self._io(shutil.rmtree, self.directory / slices.SOURCES_DIR, True)

    def _prepare(self) -> set[str]:
        """Read what is done, and copy the small files. The weight files that are here."""
        files = self.manifest.files
        split = slices.split_files(self.model_dir, files, self.part.table)
        if split is None:
            raise PermanentError(f"{self.repo} can't be split between nodes.")
        self._split = split
        self._owner = slices.owners(split, self.part.units)
        self._done = slices.finished(self.model_dir, self.manifest.commit, self.part)
        for file in slices.loaded_beside(files, split):
            if file.path not in self._done:
                target = self.directory / file.path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.model_dir / file.path, target)
                self._done[file.path] = file.size
        for file in slices.shared_files(self.model_dir, files, self.part.table):
            if file.path not in self._done:
                # The whole file, which stays in the model dir: a link takes no room
                target = self.directory / file.path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.unlink(missing_ok=True)
                os.link(self.model_dir / file.path, target)
                self._done[file.path] = file.size
        self._write_record()
        return {
            f.path for f in split if store.file_size(self.model_dir / f.path) == f.size
        }

    def _write_record(self) -> None:
        slices.write_record(
            self.directory,
            slices.new_record(self.manifest.commit, self.part, self._done),
        )

    def _is_mine(self, file: RepoFile) -> bool:
        return self._owner[file.path] == self.part.rank

    async def _check_space(self, pending: Sequence[RepoFile], here: set[str]) -> None:
        needed = sum(self.part.estimate(f) for f in pending)
        self.progress.needed[self.model_dir] = (
            self.progress.needed.get(self.model_dir, 0) + needed
        )
        reclaimed = 0
        if not keep_sources() and self.cluster.nodes() is not None:
            reclaimed = sum(
                f.size for f in self._split if f.path in here and not self._is_mine(f)
            )
        free = await self._io(store.free_bytes, self.model_dir)
        if free + reclaimed < needed:
            raise NotEnoughSpaceError(
                f"Not enough disk space for this node's part of {self.repo}: needs "
                f"{needed / 1e9:.1f} GB, {(free + reclaimed) / 1e9:.1f} GB free"
                + (f" ({KEEP_SOURCES_VARIABLE} is set)." if keep_sources() else ".")
            )

    # --- one file ---

    async def _cut_here(self, file: RepoFile, slots: anyio.Semaphore) -> None:
        async with slots:
            await self._cut(file, self.model_dir / file.path)
            await self._give_up(file)

    async def _cut(self, file: RepoFile, source: Path) -> None:
        try:
            cutting = await self._io(slices.plan_cutting, source, self.part)
            blocks = slices.cut_blocks(source, cutting)

            async def each() -> AsyncIterator[bytes]:
                while (block := await self._io(next, blocks, None)) is not None:
                    yield block

            await self._write(file, cutting.size, each())
        except SliceError as error:
            raise PermanentError(f"Can't split {self.repo}: {error}.") from error

    async def _get(self, file: RepoFile, slots: anyio.Semaphore) -> None:
        """The part of a file that isn't here."""
        waited_since: float | None = None
        while True:
            async with slots:
                if await self._get_from_nodes(file):
                    return
            now = self.progress.clock()
            if self._owner_is_downloading(file):
                waited_since = None
            elif waited_since is None:
                waited_since = now
            if waited_since is not None and now - waited_since >= self._patience(file):
                break
            await anyio.sleep(self.settings.slice_poll_interval)
        async with slots:
            await self._get_whole(file)

    def _owner_is_downloading(self, file: RepoFile) -> bool:
        node = (self.cluster.nodes() or {}).get(self._owner[file.path])
        return (
            node is not None
            and (node, file.path) not in self._bad
            and self.cluster.downloading(node)
        )

    def _patience(self, file: RepoFile) -> float:
        """How long to ask for a file nobody has, before it is fetched whole: its owner may be
        about to download it, or be back in a moment."""
        node = (self.cluster.nodes() or {}).get(self._owner[file.path])
        if node is None or (node, file.path) in self._bad:
            return 0.0
        return self.settings.slice_patience

    async def _get_from_nodes(self, file: RepoFile) -> bool:
        if not isinstance(self.hub, PeerHub):
            return False
        for peer in self.hub.peers():
            if (peer.node, file.path) in self._bad:
                continue
            try:
                async with self.hub.open_slice(
                    peer, self.repo, self.manifest.commit, file.path, self.part
                ) as response:
                    if response is None:
                        continue
                    size = int(response.headers["X-Slice-Size"])
                    await self._write(file, size, read_frames(response.content))
                    return True
            except (BadSliceError, SliceError, KeyError, ValueError) as error:
                logger.warning(
                    f"{self.repo}/{file.path}: bad part from {peer.node}: {error}"
                )
                self._bad.add((peer.node, file.path))
            except (aiohttp.ClientError, TimeoutError, ConnectionError) as error:
                logger.debug(f"{self.repo}/{file.path} from {peer.node}: {error!r}")
            self.progress.rewind(_key(file))
        return False

    async def _get_whole(self, file: RepoFile) -> None:
        """Fetch the file itself, only to cut it: another rank keeps it (or will)."""
        logger.info(f"{self.repo}/{file.path}: no node can cut it, fetching it whole")
        directory = self.directory / slices.SOURCES_DIR
        free = await self._io(store.free_bytes, self.model_dir)
        if free < file.size:
            raise NotEnoughSpaceError(
                f"Not enough disk space to fetch {file.path} of {self.repo}: needs "
                f"{file.size / 1e9:.1f} GB, {free / 1e9:.1f} GB free."
            )
        whole = transfer.Part(self.repo, directory, self.manifest, check_index=False)
        key = _key(file)
        part_size = self.progress.files[key].size
        # Its bytes count as progress, but not as the part's
        fetching = Progress(self.progress.clock)
        await transfer.fetch_file(
            self.hub, whole, file, fetching, self.settings, self.locks
        )
        self.progress.files[key].size = part_size
        await self._cut(file, directory / file.path)
        await self._io((directory / file.path).unlink, True)

    async def _write(
        self, file: RepoFile, size: int, blocks: AsyncIterator[bytes]
    ) -> None:
        """Write a part under a temporary name; rename and record it once it is all there."""
        target = self.directory / file.path
        temporary = self.directory / (file.path + PARTIAL_SUFFIX)
        key = _key(file)
        self.progress.files[key].size = size
        self.progress.rewind(key)
        free = await self._io(store.free_bytes, self.model_dir)
        if free < size:
            raise NotEnoughSpaceError(
                f"Not enough disk space for this node's part of {self.repo}: needs "
                f"{size / 1e9:.1f} GB more, {free / 1e9:.1f} GB free. Files that other nodes "
                "keep are deleted once those nodes answer."
            )

        def open_temporary() -> int:
            target.parent.mkdir(parents=True, exist_ok=True)
            return os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)

        written = 0
        descriptor = await self._io(open_temporary)
        try:
            async for block in blocks:
                await self._io(_write_all, descriptor, block)
                written += len(block)
                self.progress.advance(key, len(block))
            if written != size:
                raise SliceError(f"{written} bytes of {file.path} instead of {size}")
            await self._io(os.fsync, descriptor)
        finally:
            with anyio.CancelScope(shield=True):
                await self._io(os.close, descriptor)
        await self._io(os.replace, temporary, target)
        async with self._recording:
            self._done[file.path] = size
            await self._io(self._write_record)
        self.progress.files[key].done = True

    # --- giving up files that other ranks keep ---

    async def _give_up_later(self, file: RepoFile, slots: anyio.Semaphore) -> None:
        async with slots:
            await self._give_up(file)

    async def _give_up(self, file: RepoFile) -> None:
        """Delete a whole file another rank keeps, if that rank's node says it has it."""
        if keep_sources() or self._is_mine(file) or file.path not in self._done:
            return
        if not isinstance(self.hub, PeerHub):
            return
        nodes = self.cluster.nodes()
        node = None if nodes is None else nodes.get(self._owner[file.path])
        if node is None:
            return
        there = store.file_size(self.model_dir / file.path) == file.size
        peer = next((p for p in self.hub.peers() if p.node == node), None)
        if not there or peer is None:
            return
        if not await self.hub.holds(peer, self.repo, self.manifest.commit, file):
            return
        # The placement may have changed while the node answered
        if self.cluster.nodes() != nodes:
            return
        async with self._recording:
            await self._io(prune.remove, self.model_dir, self.manifest, [file])
            self.manifest = self.manifest.model_copy(update={"complete": False})


async def owner_first(
    hub: Source,
    cluster: Cluster,
    whole: transfer.Part,
    part: Layout,
    settings: DownloadSettings,
    clock: Callable[[], float],
) -> Callable[[transfer.Part, RepoFile], Awaitable[None]]:
    """What to await before the download of each file. A file that every rank keeps
    (``slices.shared_files``) comes from Hugging Face once: all ranks but one wait until a
    node of the cluster has it."""
    shared = await to_thread.run_sync(
        slices.shared_files, whole.model_dir, whole.manifest.files, part.table
    )
    owner = slices.owners(shared, part.units)

    async def wait(downloading: transfer.Part, file: RepoFile) -> None:
        rank = owner.get(file.path)
        if downloading.repo != whole.repo or rank is None or rank == part.rank:
            return
        if not isinstance(hub, PeerHub):
            return
        waited_since: float | None = None
        while store.file_size(downloading.model_dir / file.path) != file.size:
            for peer in hub.peers():
                commit = downloading.manifest.commit
                if await hub.holds(peer, whole.repo, commit, file):
                    return
            node = (cluster.nodes() or {}).get(rank)
            now = clock()
            if node is not None and cluster.downloading(node):
                waited_since = None
            elif waited_since is None:
                waited_since = now
            # As for a part (Slicer._patience): its owner may be about to start
            if waited_since is not None and (
                node is None or now - waited_since >= settings.slice_patience
            ):
                return
            await anyio.sleep(settings.slice_poll_interval)

    return wait


def _key(file: RepoFile) -> str:
    return f"{file.path} (this node's part)"


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(descriptor, view) :]


def parse_request(
    path: str, family: str, version: int, units: str, rank: int
) -> Layout | None:
    """The part another node asks for; None if it isn't one this node can cut."""
    if not is_safe_path(path) or len(units) > 8 * slices.MAX_RANKS:
        return None
    try:
        part = slices.layout(family, [int(unit) for unit in units.split(",")], rank)
    except ValueError:
        return None
    return part if part is not None and part.table.version == version else None
