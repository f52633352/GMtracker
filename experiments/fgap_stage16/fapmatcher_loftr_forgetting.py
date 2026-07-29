"""Forgetting helpers for LoFTR-backed FAPMatcher.

The current LoFTR smoke path does not expose internal LoFTR descriptors. Stage 16
therefore uses nearest SuperPoint descriptors as continuous node-embedding
surrogates and records that explicitly in outputs.
"""
