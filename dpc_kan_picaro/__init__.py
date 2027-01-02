"""Fused Minigolfo architecture combining Lexical SplineKAN v3, DPCNet 5:1 v3, and Picaro/Tramontana."""

from .configuration_dpc_kan_picaro import DPCKanPicaroConfig
from .modeling_dpc_kan_picaro import DPCKanPicaroForCausalLM

__all__ = ["DPCKanPicaroConfig", "DPCKanPicaroForCausalLM"]
