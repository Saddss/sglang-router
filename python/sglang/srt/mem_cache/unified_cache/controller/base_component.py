"""Base of the ControllerComponent hierarchy: per-tier request-lifecycle hooks
(prepare_for_caching_req / cleanup_after_caching_req) that run on the Controller
side, where Req and allocation are owned. Defaults are no-ops.
"""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, InsertResult
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache_components import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


class BaseControllerComponent(ABC):
    def __init__(self, cache: UnifiedRadixCache, params: CacheInitParams) -> None:
        # TODO(Jialin): controller components should emit actions through the
        # controller interface for the orchestration to apply, not reach the
        # facade directly via self.cache (e.g. evict).
        self.cache = cache
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator

    # Subclasses set this as a class attribute.
    component_type: ComponentType

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        """Prepare component data before insert, fill insert_params, return the
        effective cache_len (None means no truncation opinion)."""
        return None

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        """Release component-specific per-request resources after caching."""
        return None
