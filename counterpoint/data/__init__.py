"""Synthetic data generation (no identifiable personal data, by construction)."""
from .synthetic import GeneratorConfig, generate_history, write_history

__all__ = ["GeneratorConfig", "generate_history", "write_history"]
