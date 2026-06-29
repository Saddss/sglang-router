"""Components of Unified Radix Cache.

- **TreeCore** (``radix_tree_core.RadixTreeCore``): the pure tree mechanism. Owns
  the tree structure, per-node values, the LRU(s), bookkeeping, and KV-cache
  events -- the only object that touches that state; no scheduling policy or IO.
- **Controller** (``unified_radix_cache.UnifiedRadixCache``): the scheduling brain
  and scheduler-facing facade. Owns the scheduling policy (when to evict / backup /
  load / prefetch), the IO (HiCache controller, device/host allocators, and the
  device<->host transfer), the async ack machinery, prefetch/storage, and the
  distributed groups; holds and drives the TreeCore.
"""
