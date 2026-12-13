"""pVRAM-inspired clean-room research adaptations for Apex90.

The original E1-E48 specification was not available; nothing here claims
fidelity to it.  Each mechanism must earn its place by ablation.
"""
from .dist import Dist, linear_mix
from .fractal import CountTable, FractalHierarchy, diffuse
from .recursive import CausalRecursiveWeighting
from .resource import ContextAdmissionPolicy
from .semantic import SemanticGravity
from .temperature import CognitiveTemperature, regime_of

__all__ = ["Dist", "linear_mix", "CountTable", "FractalHierarchy", "diffuse",
           "CausalRecursiveWeighting", "ContextAdmissionPolicy",
           "SemanticGravity", "CognitiveTemperature", "regime_of"]
