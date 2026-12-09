"""Compound recipe scaling, sentinel cleanup, and padding slot masking."""

from .contracts import MaskedCompoundSlot, PolicyVersionMismatchError, SlotMaskReport
from .service import (
    DEFAULT_SENTINELS,
    is_missing_metric,
    mask_and_scale_chunk,
    mask_and_scale_chunks,
    mask_and_scale_sample,
)

__all__ = [
    "DEFAULT_SENTINELS",
    "MaskedCompoundSlot",
    "PolicyVersionMismatchError",
    "SlotMaskReport",
    "is_missing_metric",
    "mask_and_scale_chunk",
    "mask_and_scale_chunks",
    "mask_and_scale_sample",
]
