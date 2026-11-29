"""Rejestr i wbudowane adaptery treningowe ml-training-kit."""

from __future__ import annotations

from mltk.adapters.base import AdapterRegistry, AdapterValidation, RunSpec, TrainingAdapter
from mltk.adapters.dspy_gepa import DspyGepaAdapter
from mltk.adapters.packs import build_domain_pack_adapters
from mltk.adapters.tabular_gbdt import TabularGbdtAdapter
from mltk.adapters.trl_llm import TrlLlmAdapter


def get_default_registry(*, load_entry_points: bool = True) -> AdapterRegistry:
    """Tworzy rejestr z 3 rdzeniowymi adapterami Fazy 1 oraz pakietami domenowymi."""
    registry = AdapterRegistry()
    registry.register(DspyGepaAdapter())
    registry.register(TabularGbdtAdapter())
    registry.register(TrlLlmAdapter())
    for pack in build_domain_pack_adapters():
        registry.register(pack)
    if load_entry_points:
        registry.discover_entry_points()
    return registry


__all__ = [
    "AdapterRegistry",
    "AdapterValidation",
    "DspyGepaAdapter",
    "RunSpec",
    "TabularGbdtAdapter",
    "TrainingAdapter",
    "TrlLlmAdapter",
    "get_default_registry",
]
