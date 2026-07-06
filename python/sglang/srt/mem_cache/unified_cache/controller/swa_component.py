"""Controller-side SWA component: carries the request's SWA eviction boundary
into insert_params before insert."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.srt.mem_cache.unified_cache.controller.base_component import (
    BaseControllerComponent,
)
from sglang.srt.mem_cache.unified_cache_components import ComponentType

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams


class SwaControllerComponent(BaseControllerComponent):
    component_type = ComponentType.SWA

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        if is_finished:
            insert_params.swa_evicted_seqlen = req.swa_evicted_seqlen
        return None
