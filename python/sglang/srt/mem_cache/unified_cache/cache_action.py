"""A TreeCore emits CacheActions through the TreeCoreInterface to guide
Controller behavior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch

    from sglang.srt.mem_cache.unified_cache.radix_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_cache_components import ComponentType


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
    """Free unreferenced device KV slots (a SWA-aware combined free)."""

    indices: list[torch.Tensor]


class FreeComponentDeviceKV(NamedTuple):
    """Free only the given ``component_type``'s device KV slots."""

    indices: list[torch.Tensor]
    component_type: ComponentType


class FreeComponentHostKV(NamedTuple):
    """Free the given ``component_type``'s host KV pages."""

    host_indices: list[torch.Tensor]
    component_type: ComponentType


class BackupKV(NamedTuple):
    """Back up node_ids device->host in order, stopping at the first failure; the caller
    orders them parent-before-child for write-through and child-first for write-back."""

    node_ids: list[NodeId]


class SwaRemapping(NamedTuple):
    """Rebuild the SWA allocator's full->swa index mapping for loaded chunks."""

    full_indices: list[torch.Tensor]
    swa_indices: list[torch.Tensor]


class SWARecoverOnFullLocked(NamedTuple):
    """Recover an SWA tombstone whose full is locked: keep the locked full, remap it
    onto the incoming full's SWA translation, and free only the incoming full."""

    node_id: NodeId
    kept_full: torch.Tensor
    incoming_full: torch.Tensor


class SWARebuild(NamedTuple):
    """Rebuild a node's SWA value by translating its source full value, then store it."""

    node_id: NodeId
    source_value: torch.Tensor


CacheAction = (
    ReplaceWriteThroughOnNodeSplit
    | FreeDeviceKV
    | FreeComponentDeviceKV
    | FreeComponentHostKV
    | BackupKV
    | SwaRemapping
    | SWARecoverOnFullLocked
    | SWARebuild
)
