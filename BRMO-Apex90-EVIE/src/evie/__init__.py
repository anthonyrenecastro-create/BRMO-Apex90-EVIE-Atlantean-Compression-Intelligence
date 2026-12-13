"""EVIE-CE: byte/symbol predictor research scaffold for BRMO Apex90."""
from .config import PRESETS, EvieCEConfig, preset_table
from .data import MmapCorpus, lr_at, write_manifest
from .model_numpy import TinyByteMLP
from .predictor import cumulative_frequencies, quantize_frequencies

__all__ = [
    "PRESETS", "EvieCEConfig", "preset_table",
    "MmapCorpus", "lr_at", "write_manifest",
    "TinyByteMLP", "cumulative_frequencies", "quantize_frequencies",
]
