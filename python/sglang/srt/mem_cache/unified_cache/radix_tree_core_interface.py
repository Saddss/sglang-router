"""Interface of the TreeCore: the radix tree mechanism that owns the tree
structure, per-node values, the LRU(s), and bookkeeping. The Controller drives a
TreeCore exclusively through this surface, so an alternative implementation (e.g.
a Rust TreeCore) can satisfy it without subclassing the Python tree.

The surface starts minimal -- only ``reset()``, the one Controller-driven tree
method ``RadixTreeCore`` implements today -- and grows as the tree operations
(match/insert/evict, the locks, the size accessors, ...) migrate onto the
TreeCore.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class RadixTreeCoreInterface(ABC):
    """Methods the Controller invokes on the Tree Core. The Controller treats the
    Tree Core as opaque behind this surface, which grows as tree operations
    migrate onto the TreeCore."""

    @abstractmethod
    def reset(self) -> None:
        """Drop the entire tree and reinitialize empty state."""
        ...
