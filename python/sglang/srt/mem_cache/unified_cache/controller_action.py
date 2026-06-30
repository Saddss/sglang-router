"""A TreeCore emits ControllerActions through the TreeCoreInterface to guide
Controller behavior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch

    from sglang.srt.mem_cache.unified_cache.radix_tree_core_interface import NodeId


class ReplaceWriteThroughOnNodeSplit(NamedTuple):
    """Replace the pending write-through node on a node split:

        parent -> node    =>    parent -> new_node -> new_child

    old_node_id (the pre-split node) is replaced by new_node_id + new_child_node_id.
    """

    ack_id: int
    old_node_id: NodeId
    new_node_id: NodeId
    new_child_node_id: NodeId


class FreeDeviceKV(NamedTuple):
    """Free unreferenced device KV slots."""

    indices: list[torch.Tensor]


ControllerAction = ReplaceWriteThroughOnNodeSplit | FreeDeviceKV
