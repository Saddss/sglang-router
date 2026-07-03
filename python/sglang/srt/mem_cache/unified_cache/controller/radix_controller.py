"""The Controller: owns orchestration-level state -- the request-to-token pool and
the token->KV memory pool allocator, and more as the split proceeds -- that the
tree components and the orchestration facade access. Paired with the RadixTreeCore
under the UnifiedRadixCache facade.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.srt.mem_cache.unified_cache.controller.base_component import (
    BaseControllerComponent,
)
from sglang.srt.mem_cache.unified_cache.controller.full_component import (
    FullControllerComponent,
)
from sglang.srt.mem_cache.unified_cache.controller.mamba_component import (
    MambaControllerComponent,
)
from sglang.srt.mem_cache.unified_cache.controller.radix_controller_interface import (
    RadixControllerInterface,
)
from sglang.srt.mem_cache.unified_cache.controller.swa_component import (
    SwaControllerComponent,
)
from sglang.srt.mem_cache.unified_cache_components import ComponentType

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, InsertResult
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


CONTROLLER_COMPONENT_REGISTRY: dict[ComponentType, type[BaseControllerComponent]] = {
    ComponentType.FULL: FullControllerComponent,
    ComponentType.MAMBA: MambaControllerComponent,
    ComponentType.SWA: SwaControllerComponent,
}


class RadixController(RadixControllerInterface):
    def __init__(self, cache: UnifiedRadixCache, params: CacheInitParams) -> None:
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        # Build the controller-side components (request-lifecycle hooks), pointing
        # each at the facade as its ``self.cache`` so they reach evict.
        registry = CONTROLLER_COMPONENT_REGISTRY
        if params.controller_component_registry_override:
            registry = {
                **CONTROLLER_COMPONENT_REGISTRY,
                **params.controller_component_registry_override,
            }
        self.components: dict[ComponentType, BaseControllerComponent] = {
            ct: registry[ct](cache, params) for ct in params.tree_components
        }
        self.components_tuple: tuple[BaseControllerComponent, ...] = tuple(
            self.components.values()
        )

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> int:
        """Run prepare across the components; return the min effective cache_len
        (capped at token_ids_len)."""
        effective_cache_len = token_ids_len
        for comp in self.components_tuple:
            cl = comp.prepare_for_caching_req(
                req=req,
                insert_params=insert_params,
                token_ids_len=token_ids_len,
                is_finished=is_finished,
            )
            if cl is not None:
                effective_cache_len = min(effective_cache_len, cl)
        return effective_cache_len

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        """Run cleanup across the components."""
        for comp in self.components_tuple:
            comp.cleanup_after_caching_req(
                req,
                is_finished=is_finished,
                insert_result=insert_result,
                insert_params=insert_params,
            )
