"""Controller-side Full component: no request-lifecycle work (Full needs none)."""

from __future__ import annotations

from sglang.srt.mem_cache.unified_cache.controller.base_component import (
    BaseControllerComponent,
)
from sglang.srt.mem_cache.unified_cache_components import ComponentType


class FullControllerComponent(BaseControllerComponent):
    component_type = ComponentType.FULL
