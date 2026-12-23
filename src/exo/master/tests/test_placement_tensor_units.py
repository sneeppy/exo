"""Tensor parallelism by units: a family that can be split unevenly gives each node a whole
number of units, as even as the nodes' memory allows."""

from collections.abc import Mapping

import pytest

from exo.master.placement import place_instance, shard_bytes
from exo.master.placement_utils import allocate_tensor_units, tensor_units_fit
from exo.master.tests.conftest import create_node_network, create_socket_connection
from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.common import NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.placement import PlacementRequest
from exo.shared.types.profiling import MemoryUsage
from exo.shared.types.topology import Connection
from exo.shared.types.worker.instances import Instance, InstanceMeta
from exo.shared.types.worker.shards import Sharding, TensorShardMetadata


def _kimi(size_gb: float = 1453) -> ModelCard:
    return ModelCard(
        model_id=ModelId("test-org/kimi"),
        model_type="kimi_k31",
        storage_size=Memory.from_gb(size_gb),
        n_layers=93,
        hidden_size=7168,
        num_key_value_heads=96,
        supports_tensor=True,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
    )


def _place(
    card: ModelCard, free_gb: Mapping[NodeId, float], min_nodes: int | None = None
) -> Instance:
    """Place on nodes that are all connected to each other."""
    topology = Topology()
    for node in free_gb:
        topology.add_node(node)
    port = 0
    for source in free_gb:
        for sink in free_gb:
            if source != sink:
                port += 1
                topology.add_connection(
                    Connection(
                        source=source, sink=sink, edge=create_socket_connection(port)
                    )
                )
    placed = place_instance(
        PlacementRequest(
            model_card=card,
            sharding=Sharding.Tensor,
            instance_meta=InstanceMeta.MlxRing,
            min_nodes=len(free_gb) if min_nodes is None else min_nodes,
        ),
        topology,
        {},
        {
            node: MemoryUsage(
                ram_total=Memory.from_gb(2 * free),
                ram_available=Memory.from_gb(free),
                swap_total=Memory(),
                swap_available=Memory(),
            )
            for node, free in free_gb.items()
        },
        {node: create_node_network() for node in free_gb},
        {node: [Backend.MlxMetal] for node in free_gb},
    )
    (instance,) = placed.values()
    return instance


def _shards(instance: Instance) -> dict[NodeId, TensorShardMetadata]:
    assignments = instance.shard_assignments
    shards: dict[NodeId, TensorShardMetadata] = {}
    for node, runner in assignments.node_to_runner.items():
        shard = assignments.runner_to_shard[runner]
        assert isinstance(shard, TensorShardMetadata)
        shards[node] = shard
    return shards


@pytest.mark.parametrize(
    "total,caps,expected",
    [
        # Room for an equal split: equal, however much more some nodes could hold
        (96, [96, 96, 20, 20, 20, 20], [16, 16, 16, 16, 16, 16]),
        # The small nodes are full, and the large ones share the rest equally
        (96, [28, 28, 13, 13, 13, 13], [22, 22, 13, 13, 13, 13]),
        (96, [13, 28, 13, 28, 13, 13], [13, 22, 13, 22, 13, 13]),
        # What's left over goes to the nodes with the most room
        (8, [3, 9, 4], [2, 3, 3]),
        (6, [3, 2, 1], [3, 2, 1]),
        (3, [5, 5, 5], [1, 1, 1]),
    ],
)
def test_units_are_as_even_as_the_caps_allow(
    total: int, caps: list[int], expected: list[int]
) -> None:
    assert allocate_tensor_units(total, caps) == expected


@pytest.mark.parametrize(
    "total,caps",
    [
        (96, [40, 40]),  # not enough room
        (96, [96, 96, 0]),  # a node with no room for even one unit
        (2, [5, 5, 5]),  # more nodes than units
    ],
)
def test_units_that_do_not_fit_are_refused(total: int, caps: list[int]) -> None:
    assert not tensor_units_fit(total, caps)
    with pytest.raises(ValueError):
        allocate_tensor_units(total, caps)


def test_unequal_nodes_get_unequal_shares_within_their_memory() -> None:
    large = [NodeId(), NodeId()]
    small = [NodeId() for _ in range(4)]
    free = {node: 490.0 for node in large} | {node: 240.0 for node in small}

    shards = _shards(_place(_kimi(), free))

    for node, shard in shards.items():
        assert shard.units is not None
        assert len(shard.units) == 6
        assert sum(shard.units) == 96
        assert shard.units[shard.device_rank] == (22 if node in large else 13)
        assert shard_bytes(shard) < Memory.from_gb(free[node]).in_bytes
    # Every rank has the same list: each finds its own part by the ranks before it
    assert len({tuple(shard.units or []) for shard in shards.values()}) == 1
    # Between them, the whole model and five more copies of what isn't split
    total = sum(shard_bytes(shard) for shard in shards.values())
    replicated = 0.012 * _kimi().resident_size.in_bytes
    assert total == pytest.approx(  # pyright: ignore[reportUnknownMemberType]
        _kimi().resident_size.in_bytes + 5 * replicated, rel=1e-6
    )


def test_equal_nodes_get_equal_shares() -> None:
    free = {NodeId(): 400.0 for _ in range(6)}
    for shard in _shards(_place(_kimi(), free)).values():
        assert shard.units == [16] * 6


def test_refused_when_the_parts_do_not_fit_though_the_model_would() -> None:
    # 1560 GB for a 1453 GB model, but not with room kept free and a copy of the
    # replicated weights on each node
    free = {NodeId(): 300.0 for _ in range(2)} | {NodeId(): 240.0 for _ in range(4)}
    with pytest.raises(
        ValueError, match="Not enough memory: Tensor sharding of test-org/kimi"
    ):
        _place(_kimi(), free)


def test_refused_when_a_node_has_no_room_for_a_part() -> None:
    free = {NodeId(): 1000.0, NodeId(): 1000.0, NodeId(): 20.0}
    with pytest.raises(ValueError, match="can use only about 20.0 GB"):
        _place(_kimi(), free)


def test_a_single_node_that_holds_the_model_runs_it_whole() -> None:
    instance = _place(_kimi(30), {NodeId(): 64.0}, min_nodes=1)
    (shard,) = instance.shard_assignments.runner_to_shard.values()
    assert not isinstance(shard, TensorShardMetadata)


def test_other_families_are_still_split_equally() -> None:
    card = _kimi(30).model_copy(update={"model_type": None, "hidden_size": 1024})
    for shard in _shards(_place(card, {NodeId(): 64.0, NodeId(): 32.0})).values():
        assert shard.units is None
        assert shard_bytes(shard) == Memory.from_gb(15).in_bytes
