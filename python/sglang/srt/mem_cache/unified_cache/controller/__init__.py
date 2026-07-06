"""The Controller side of the Unified Radix Cache.

Holds the RadixController (orchestration-level state + APIs) and the
ControllerComponent hierarchy (per-tier request-lifecycle hooks such as
prepare_for_caching_req / cleanup_after_caching_req).
"""
