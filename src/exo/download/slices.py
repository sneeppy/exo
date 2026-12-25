"""A tensor parallel rank's part of a model's weight files, cut without MLX.

With ``EXO_PER_NODE_DOWNLOAD``, a node that runs a model split by units (see
``PlacementRules.tensor_parallel_units``) keeps only its part of every weight file, in
``<model dir>/.exo-slices/<commit, units, rank, version>/``, under the files' own names and with
the files a model loads besides its weights, so the directory loads like a model.

The weight files themselves (the sources) are shared out: each is kept by one rank
(:func:`owners`), so the cluster holds the model once, plus the parts. Weights outside the
index (a vision tower) aren't split, and stay in the model dir of every node. So do files
with tensors read from them while the model runs (:func:`shared_files`), which the parts
link to.

    <model dir>/config.json, vision/...           on every node
    <model dir>/model-00001-of-00369.safetensors  on the rank that owns it
    <model dir>/.exo-slices/<...>/model-*         every file, this rank's part

No network here; everything is blocking.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from pydantic import ValidationError

from exo.download.hub import RepoFile
from exo.shared.types.worker.shards import ShardMetadata, sliced_units
from exo.utils.pydantic_ext import FrozenModel
from exo.worker.engines.mlx.models.spec import SliceRule, TensorSlices
from exo.worker.engines.mlx.models.spec_registry import family_spec_for_model_type

KEEP_SOURCES_VARIABLE: Final = "EXO_TENSOR_SLICES_KEEP_SOURCES"
SLICES_DIR: Final = ".exo-slices"
RECORD: Final = "slices.json"
# Whole files fetched only to cut a part out of them
SOURCES_DIR: Final = "sources"
INDEX_SUFFIX: Final = ".safetensors.index.json"
MAX_RANKS: Final = 1024

_BLOCK: Final = 16 << 20
_READ: Final = 64 << 20
# Parts of a row at least this long are read one by one, rather than with what is between them
_WORTH_A_READ: Final = 64 << 10

_BITS: Final[Mapping[str, int]] = {
    **dict.fromkeys(("F64", "I64", "U64", "C64"), 64),
    **dict.fromkeys(("F32", "I32", "U32"), 32),
    **dict.fromkeys(("F16", "BF16", "I16", "U16"), 16),
    **dict.fromkeys(("I8", "U8", "BOOL", "F8_E4M3", "F8_E5M2", "F8_E8M0"), 8),
}


def keep_sources() -> bool:
    """Whether whole files that other nodes keep stay here too (to go back to an older exo)."""
    value = os.environ.get(KEEP_SOURCES_VARIABLE, "").strip().lower()
    return value in ("1", "true", "yes", "on")


class SliceError(ValueError):
    """A file that can't be split as the family's rules say."""


@dataclass(frozen=True)
class Layout:
    """One rank's part of a model split by ``units``."""

    family: str
    table: TensorSlices
    units: tuple[int, ...]
    rank: int
    # The fraction of the weights every rank holds whole (for estimates)
    replicated: float = 0.0

    @property
    def share(self) -> float:
        split = self.units[self.rank] / sum(self.units)
        return self.replicated + (1 - self.replicated) * split

    def estimate(self, file: RepoFile) -> int:
        """About how large this rank's part of ``file`` is, before it is cut."""
        return int(file.size * self.share)


def layout(family: str, units: Sequence[int], rank: int) -> Layout | None:
    """None unless the family's files can be split."""
    spec = family_spec_for_model_type(family)
    if spec is None or spec.tensor_slices is None:
        return None
    if (
        not 0 < len(units) <= MAX_RANKS
        or not 0 <= rank < len(units)
        or any(unit < 1 for unit in units)
    ):
        return None
    return Layout(
        family,
        spec.tensor_slices,
        tuple(units),
        rank,
        spec.placement.tensor_parallel_replicated_fraction,
    )


def layout_of(shard: ShardMetadata | None) -> Layout | None:
    """The part of the files ``shard`` needs, if it doesn't need them whole."""
    if shard is None or (units := sliced_units(shard)) is None:
        return None
    model_type = shard.model_card.model_type
    return None if model_type is None else layout(model_type, units, shard.device_rank)


# --- which files ---------------------------------------------------------------------


def split_files(
    model_dir: Path, files: Sequence[RepoFile], table: TensorSlices
) -> list[RepoFile] | None:
    """The weight files named in the model's index that are split, in order. None if there
    is no index here, or it names a tensor the family has no rule for: such a model is loaded
    from whole files."""
    weights = _weight_files(model_dir, files, table)
    return None if weights is None else weights[0]


def shared_files(
    model_dir: Path, files: Sequence[RepoFile], table: TensorSlices
) -> list[RepoFile]:
    """The index's weight files every rank keeps whole, for the tensors read from them while
    the model runs (``SliceRule.from_file``)."""
    weights = _weight_files(model_dir, files, table)
    return [] if weights is None else weights[1]


def _weight_files(
    model_dir: Path, files: Sequence[RepoFile], table: TensorSlices
) -> tuple[list[RepoFile], list[RepoFile]] | None:
    """(split, shared) weight files of the index"""
    indexes = [f for f in files if f.path.endswith(INDEX_SUFFIX) and "/" not in f.path]
    if len(indexes) != 1:
        return None
    try:
        raw: object = json.loads((model_dir / indexes[0].path).read_text()).get(  # pyright: ignore[reportAny]
            "weight_map"
        )
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(raw, dict) or not raw:
        return None
    weight_map = cast(dict[object, object], raw)
    rules: list[tuple[SliceRule, str]] = []
    for key, name in weight_map.items():
        rule = table.rule(key) if isinstance(key, str) else None
        if rule is None:
            return None
        rules.append((rule, str(name)))
    listed = {f.path: f for f in files}
    names = {name for _, name in rules}
    if not names <= listed.keys():
        return None
    shared = {name for rule, name in rules if rule.from_file}
    # A file that stays whole can't hold what is to be split
    if any(rule.axis is not None and name in shared for rule, name in rules):
        return None
    return (
        [listed[name] for name in sorted(names - shared)],
        [listed[name] for name in sorted(shared)],
    )


def owners(split: Sequence[RepoFile], units: Sequence[int]) -> dict[str, int]:
    """Which rank keeps each source: runs of files, in proportion to the ranks' units.

    Every node works this out for itself, so it may depend on nothing but its arguments.
    """
    total_bytes, total_units = sum(f.size for f in split), sum(units)
    result: dict[str, int] = {}
    before = 0
    for file in sorted(split, key=lambda f: f.path):
        # The unit the middle of the file falls into, in integers
        unit = (2 * before + file.size) * total_units // max(1, 2 * total_bytes)
        before += file.size
        rank = 0
        while rank < len(units) - 1 and unit >= units[rank]:
            unit -= units[rank]
            rank += 1
        result[file.path] = rank
    return result


def can_slice(model_dir: Path, files: Sequence[RepoFile], part: Layout) -> bool:
    """Whether ``part`` can be cut from, and kept in, this dir."""
    return not model_dir.is_symlink() and (
        split_files(model_dir, files, part.table) is not None
    )


def sources(
    model_dir: Path, files: Sequence[RepoFile], part: Layout
) -> list[RepoFile] | None:
    """The files a node with ``part`` keeps whole: the sources it owns, and all that isn't
    split. None if the model can't be sliced."""
    if model_dir.is_symlink():
        return None
    split = split_files(model_dir, files, part.table)
    if split is None:
        return None
    owner = owners(split, part.units)
    return [f for f in files if owner.get(f.path, part.rank) == part.rank]


# --- what is on disk -----------------------------------------------------------------


class Record(FrozenModel):
    """What a slices dir holds: ``files`` are the finished ones, with their sizes."""

    commit: str
    family: str
    version: int
    units: list[int]
    rank: int
    files: dict[str, int]


def slices_dir(model_dir: Path, commit: str, part: Layout) -> Path:
    units = "-".join(str(unit) for unit in part.units)
    if len(units) > 100:
        units = hashlib.sha256(units.encode()).hexdigest()[:16]
    name = f"{re.sub(r'[^0-9A-Za-z]', '_', commit)[:40]}_{units}_r{part.rank}_v{part.table.version}"
    return model_dir / SLICES_DIR / name


def is_slices_dir(path: Path) -> bool:
    return path.parent.name == SLICES_DIR


def new_record(commit: str, part: Layout, files: Mapping[str, int]) -> Record:
    return Record(
        commit=commit,
        family=part.family,
        version=part.table.version,
        units=list(part.units),
        rank=part.rank,
        files=dict(files),
    )


def read_record(directory: Path) -> Record | None:
    try:
        return Record.model_validate_json((directory / RECORD).read_bytes())
    except (OSError, ValidationError):
        return None


def write_record(directory: Path, record: Record) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / (RECORD + ".tmp")
    with temporary.open("w") as file:
        file.write(record.model_dump_json(by_alias=True))
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, directory / RECORD)


def finished(model_dir: Path, commit: str, part: Layout) -> dict[str, int]:
    """The files of this part that are done and still there, with their sizes."""
    directory = slices_dir(model_dir, commit, part)
    record = read_record(directory)
    if record is None or record != new_record(commit, part, record.files):
        return {}
    return {
        path: size
        for path, size in record.files.items()
        if _size(directory / path) == size
    }


def loaded_beside(
    files: Sequence[RepoFile], split: Sequence[RepoFile]
) -> list[RepoFile]:
    """The small files a model loads with its weights (configs, the tokenizer)."""
    weights = {f.path for f in split}
    return [
        f
        for f in files
        if f.path not in weights and not f.path.endswith(".safetensors")
    ]


def is_complete(
    model_dir: Path, commit: str, files: Sequence[RepoFile], part: Layout
) -> bool:
    """Whether the model loads from this part. Sources that are gone don't matter then."""
    split = split_files(model_dir, files, part.table)
    if split is None:
        return False
    done = finished(model_dir, commit, part)
    whole = {f.path for f in files} - {f.path for f in split}
    needed = [
        *split,
        *shared_files(model_dir, files, part.table),
        *loaded_beside(files, split),
    ]
    return all(f.path in done for f in needed) and all(
        _size(model_dir / f.path) == f.size for f in files if f.path in whole
    )


def bytes_here(
    model_dir: Path, commit: str, files: Sequence[RepoFile], part: Layout
) -> tuple[int, int] | None:
    """(bytes there, bytes in all, about) of what a node with ``part`` keeps. None if the
    model can't be sliced."""
    kept = sources(model_dir, files, part)
    split = split_files(model_dir, files, part.table)
    if kept is None or split is None:
        return None
    done = finished(model_dir, commit, part)
    here = sum(f.size for f in kept if _size(model_dir / f.path) == f.size)
    cut = sum(done.get(f.path, 0) for f in split)
    total = sum(f.size for f in kept) + sum(
        done.get(f.path, part.estimate(f)) for f in split
    )
    return here + cut, total


def layouts_here(model_dir: Path) -> list[tuple[Path, Record]]:
    """Every slices dir of the model, with its record."""
    return [
        (directory, record)
        for directory in sorted((model_dir / SLICES_DIR).glob("*"))
        if (record := read_record(directory)) is not None
    ]


def drop_others(model_dir: Path, keep: Sequence[Path]) -> int:
    """Delete the parts of other layouts; returns how many there were."""
    dropped = 0
    for directory in (model_dir / SLICES_DIR).glob("*"):
        if directory not in keep and directory.is_dir():
            shutil.rmtree(directory)
            dropped += 1
    return dropped


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


# --- cutting a file --------------------------------------------------------------------


@dataclass(frozen=True)
class _Cut:
    """``[start, end)`` bytes of each of ``segments`` equal parts of each of ``rows`` rows."""

    offset: int
    rows: int
    segments: int
    segment: int
    start: int
    end: int


@dataclass(frozen=True)
class Cutting:
    """A rank's part of one safetensors file, itself a safetensors file."""

    header: bytes
    cuts: tuple[_Cut, ...]
    size: int


def plan_cutting(source: Path, part: Layout) -> Cutting:
    """Where a rank's part of ``source`` is, from the file's header."""
    with source.open("rb") as file:
        prefix = file.read(8)
        if len(prefix) != 8:
            raise SliceError(f"{source.name} isn't a safetensors file")
        (length,) = cast(tuple[int], struct.unpack("<Q", prefix))
        if length > 100_000_000:
            raise SliceError(f"{source.name} isn't a safetensors file")
        try:
            header = cast(dict[str, dict[str, object]], json.loads(file.read(length)))
        except ValueError as error:
            raise SliceError(f"{source.name} has an unreadable header") from error
    metadata = header.pop("__metadata__", None)
    tensors = sorted(
        header.items(), key=lambda item: cast(list[int], item[1]["data_offsets"])
    )
    out: dict[str, object] = {} if metadata is None else {"__metadata__": metadata}
    cuts: list[_Cut] = []
    position = 0
    for name, tensor in tensors:
        dtype, shape = (
            cast(str, tensor["dtype"]),
            list(cast(list[int], tensor["shape"])),
        )
        first, last = cast(list[int], tensor["data_offsets"])
        cut, shape = _cut(name, dtype, shape, 8 + length + first, last - first, part)
        size = cut.rows * cut.segments * (cut.end - cut.start)
        out[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [position, position + size],
        }
        position += size
        cuts.append(cut)
    text = json.dumps(out, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return Cutting(
        struct.pack("<Q", len(text)) + text, tuple(cuts), 8 + len(text) + position
    )


def _cut(
    name: str, dtype: str, shape: list[int], offset: int, size: int, part: Layout
) -> tuple[_Cut, list[int]]:
    rule = part.table.rule(name)
    if rule is None:
        raise SliceError(f"No rule for splitting {name}")
    if rule.axis is None:
        return _Cut(offset, 1, 1, size, 0, size), shape
    bits = _BITS.get(dtype)
    if bits is None:
        raise SliceError(f"Can't split {name}: its type is {dtype}")
    axis = rule.axis + len(shape) if rule.axis < 0 else rule.axis
    if not 0 <= axis < len(shape):
        raise SliceError(f"Can't split {name}: its shape is {shape}")
    if math.prod(shape) * bits // 8 != size:
        raise SliceError(f"{name} isn't as large as its shape says")
    total = sum(part.units)
    segment, rest = divmod(shape[axis], rule.segments)
    if rest or segment % total:
        raise SliceError(
            f"Can't split {name}: {shape[axis]} doesn't divide into {rule.segments} times "
            f"{total} units"
        )
    per_unit = segment // total
    start = sum(part.units[: part.rank]) * per_unit
    end = start + part.units[part.rank] * per_unit
    inner = math.prod(shape[axis + 1 :]) * bits // 8
    cut = _Cut(
        offset,
        math.prod(shape[:axis]),
        rule.segments,
        segment * inner,
        start * inner,
        end * inner,
    )
    return cut, [
        *shape[:axis],
        (end - start) * rule.segments,
        *shape[axis + 1 :],
    ]


def cut_blocks(source: Path, cutting: Cutting) -> Iterator[bytes]:
    """The bytes of the part, in blocks. The file may be deleted meanwhile, not changed."""
    yield cutting.header
    descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        for cut in cutting.cuts:
            yield from _cut_blocks(descriptor, cut)
    finally:
        os.close(descriptor)


def _cut_blocks(descriptor: int, cut: _Cut) -> Iterator[bytes]:
    width = cut.end - cut.start
    row = cut.segments * cut.segment
    if width == 0 or cut.rows == 0:
        return
    if width >= _WORTH_A_READ or cut.rows * cut.segments == 1:
        for at in range(cut.rows * cut.segments):
            first = cut.offset + at * cut.segment + cut.start
            for step in range(0, width, _BLOCK):
                yield _read(descriptor, min(_BLOCK, width - step), first + step)
        return

    # Only nodes that run models cut, and those have numpy with MLX's packages
    import numpy as np

    rows = max(1, _READ // row)
    for at in range(0, cut.rows, rows):
        count = min(rows, cut.rows - at)
        data = _read(descriptor, count * row, cut.offset + at * row)
        view = np.frombuffer(data, dtype=np.uint8).reshape(
            count, cut.segments, cut.segment
        )
        yield view[:, :, cut.start : cut.end].tobytes()


def _read(descriptor: int, size: int, offset: int) -> bytes:
    pieces: list[bytes] = []
    while size > 0:
        piece = os.pread(descriptor, size, offset)
        if not piece:
            raise SliceError("A weight file is shorter than its header says")
        pieces.append(piece)
        offset += len(piece)
        size -= len(piece)
    return pieces[0] if len(pieces) == 1 else b"".join(pieces)
