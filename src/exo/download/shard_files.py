"""Select which repository files a pipeline shard needs.

Controlled by ``EXO_PER_NODE_DOWNLOAD`` (off by default). When enabled and a
node is assigned a strict sub-range of layers via ``PipelineShardMetadata``,
only the safetensors files that contain tensors for those layers or shared
tensors (embeddings, final norm, LM head, vision tower, etc.) are required.

Any ambiguity or missing index falls back to downloading the full file list.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from exo.download.hub import RepoFile
from exo.shared.types.worker.shards import (
    PipelineShardMetadata,
    ShardMetadata,
    per_node_download_enabled,
)

# Strict prefixes for text-model decoder layers. Keys that do not match
# (e.g. vision_tower.*.layers.N, embed_tokens, norm, lm_head) return None and
# are treated as shared across all pipeline stages.
_LAYER_RE = re.compile(
    r"^(?:model\.|language_model\.(?:model\.)?|model\.language_model\.)?layers\.(\d+)\."
)


def enabled() -> bool:
    """Whether per-node pipeline shard downloading is enabled."""
    return per_node_download_enabled()


def is_partial(shard: ShardMetadata | None) -> bool:
    """Whether ``shard`` should download only a subset of the model's weight files."""
    if not enabled() or not isinstance(shard, PipelineShardMetadata):
        return False
    if shard.n_layers <= 0:
        return False
    return shard.start_layer > 0 or shard.end_layer < shard.n_layers


def layer_of(key: str) -> int | None:
    """Return the decoder layer index for ``key``, or ``None`` if it is shared."""
    match = _LAYER_RE.match(key)
    if match is None:
        return None
    return int(match.group(1))


def files_for_layers(
    weight_map: Mapping[str, str],
    start_layer: int,
    end_layer: int,
    n_layers: int,
) -> set[str]:
    """Return filenames from ``weight_map`` needed for layers ``[start_layer, end_layer)``.

    Shared tensors (``layer_of(key) is None``) are included on every stage.
    Extra layers with index ``>= n_layers`` (e.g. MTP heads) are included on
    the last stage (``end_layer == n_layers``).
    """
    needed: set[str] = set()
    is_last = end_layer >= n_layers
    for key, filename in weight_map.items():
        layer = layer_of(key)
        if (
            layer is None
            or start_layer <= layer < end_layer
            or (layer >= n_layers and is_last)
        ):
            needed.add(filename)
    return needed


def index_files(files: Iterable[RepoFile]) -> list[RepoFile]:
    """Return the safetensors index files listed in ``files``."""
    return [f for f in files if f.path.endswith(".safetensors.index.json")]


def needed_files(
    model_dir: Path,
    files: list[RepoFile],
    shard: ShardMetadata | None,
) -> list[RepoFile]:
    """Filter ``files`` down to what ``shard`` needs, using index files in ``model_dir``.

    Non-safetensors files and safetensors files not referenced by any index are
    always kept. If ``shard`` is not partial or any index file is missing or
    unreadable, the full ``files`` list is returned unchanged.
    """
    if not is_partial(shard):
        return list(files)
    assert isinstance(shard, PipelineShardMetadata)

    indexes = index_files(files)
    if not indexes:
        return list(files)

    indexed: set[str] = set()
    kept: set[str] = set()
    for index_file in indexes:
        index_path = model_dir / index_file.path
        try:
            raw: object = json.loads(index_path.read_text()).get("weight_map")  # pyright: ignore[reportAny]
        except (OSError, ValueError, AttributeError):
            return list(files)
        if not isinstance(raw, dict) or not raw:
            return list(files)
        weight_map: dict[str, str] = {}
        for k, v in raw.items():  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(k, str) or not isinstance(v, str):
                return list(files)
            weight_map[k] = v

        folder = Path(index_file.path).parent
        for filename in set(weight_map.values()):
            indexed.add((folder / filename).as_posix())
        for filename in files_for_layers(
            weight_map, shard.start_layer, shard.end_layer, shard.n_layers
        ):
            kept.add((folder / filename).as_posix())

    return [
        f
        for f in files
        if not f.path.endswith(".safetensors")
        or f.path not in indexed
        or f.path in kept
    ]
