"""Interface of the Controller: the orchestration-level state and APIs that the
tree components and the orchestration facade rely on. The Controller owns the
request-to-token pool and the token->KV memory pool allocator; this surface grows
as more orchestration state and logic migrate onto it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, InsertResult
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.unified_cache.controller.base_component import (
        BaseControllerComponent,
    )


class RadixControllerInterface(ABC):
    """State + APIs the tree components and orchestration facade invoke on the
    Controller. This surface grows as orchestration-level state and logic migrate
    onto the Controller."""

    req_to_token_pool: ReqToTokenPool
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    components_tuple: tuple[BaseControllerComponent, ...]

    @abstractmethod
    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> int:
        """Run prepare across the components; return the effective cache_len."""
        ...

    @abstractmethod
    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        """Run cleanup across the components."""
        ...
