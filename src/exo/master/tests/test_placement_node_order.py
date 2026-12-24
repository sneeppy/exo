"""Ranks follow the nodes' names, not the order in which the nodes were found."""

import pytest

from exo.master.placement import place_instance
from exo.master.tests.conftest import create_node_network, create_socket_connection
from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.common import NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.placement import PlacementRequest
from exo.shared.types.profiling import MemoryUsage, NodeIdentity
from exo.shared.types.topology import Connection
from exo.shared.types.worker.instances import InstanceMeta
from exo.shared.types.worker.shards import Sharding

# Ids in another order than the names, and a name that text order would put second
NAMES = {
    NodeId("d"): "mac-studio-1",
    NodeId("b"): "Mac-Studio-2",
    NodeId("c"): "mac-studio-3",
    NodeId("a"): "mac-studio-10",
}


def _ranked(found: list[NodeId], sharding: Sharding, min_nodes: int) -> list[str]:
    """The names of the placed nodes by rank, on nodes all connected to each other and
    found in the order of ``found``."""
    topology = Topology()
    for node in found:
        topology.add_node(node)
    port = 0
    for source in found:
        for sink in found:
            if source != sink:
                port += 1
                topology.add_connection(
                    Connection(
                        source=source, sink=sink, edge=create_socket_connection(port)
                    )
                )
    card = ModelCard(
        model_id=ModelId("test-org/model"),
        storage_size=Memory.from_gb(10),
        n_layers=40,
        hidden_size=1024,
        supports_tensor=True,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
    )
    (instance,) = place_instance(
        PlacementRequest(
            model_card=card,
            sharding=sharding,
            instance_meta=InstanceMeta.MlxRing,
            min_nodes=min_nodes,
        ),
        topology,
        {},
        {
            node: MemoryUsage(
                ram_total=Memory.from_gb(64),
                ram_available=Memory.from_gb(32),
                swap_total=Memory(),
                swap_available=Memory(),
            )
            for node in found
        },
        {node: create_node_network() for node in found},
        {node: [Backend.MlxMetal] for node in found},
        node_identities={
            node: NodeIdentity(friendly_name=NAMES[node]) for node in found
        },
    ).values()
    assignments = instance.shard_assignments
    ranks = {
        assignments.runner_to_shard[runner].device_rank: NAMES[node]
        for node, runner in assignments.node_to_runner.items()
    }
    return [ranks[rank] for rank in sorted(ranks)]


@pytest.mark.parametrize("sharding", [Sharding.Pipeline, Sharding.Tensor])
@pytest.mark.parametrize("found", ["abcd", "dcba", "cadb"])
def test_ranks_follow_the_names(sharding: Sharding, found: str) -> None:
    assert _ranked([NodeId(n) for n in found], sharding, 4) == list(NAMES.values())


@pytest.mark.parametrize("found", ["abcd", "dcba", "cadb"])
def test_of_equal_groups_the_first_by_name_is_taken(found: str) -> None:
    ranked = _ranked([NodeId(n) for n in found], Sharding.Pipeline, 2)
    assert ranked == ["mac-studio-1", "Mac-Studio-2"]
