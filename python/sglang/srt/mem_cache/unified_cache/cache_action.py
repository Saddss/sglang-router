"""A TreeCore emits CacheActions through the TreeCoreInterface to guide
Controller behavior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch

    from sglang.srt.mem_cache.hicache_storage import PoolTransfer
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


class BackupKVSpec(NamedTuple):
    """One node's device->host backup transfer spec."""

    node_id: NodeId
    device_value: torch.Tensor
    comp_xfers: dict[ComponentType, list[PoolTransfer]]


class BackupKV(NamedTuple):
    """Back up a node and its unbacked ancestors from device to host
    (write-through or write-back eviction)."""

    specs: list[BackupKVSpec]


class SwaRemapping(NamedTuple):
    """Rebuild the SWA allocator's full->swa index mapping for loaded chunks."""

    full_indices: list[torch.Tensor]
    swa_indices: list[torch.Tensor]


CacheAction = (
    ReplaceWriteThroughOnNodeSplit
    | FreeDeviceKV
    | FreeComponentDeviceKV
    | FreeComponentHostKV
    | BackupKV
    | SwaRemapping
)
