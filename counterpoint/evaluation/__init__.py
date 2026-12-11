"""Evaluation: ground-truth simulation, baselines, paired scenario sweeps."""
from .baselines import NaiveBaseline
from .experiments import CONFIGURATIONS, paired_deltas, run_experiment, summarise
from .metrics import DayOutcome, abandon_probability, score_day, simulate_realised_demand

__all__ = [
    "NaiveBaseline", "CONFIGURATIONS", "run_experiment", "summarise", "paired_deltas",
    "DayOutcome", "score_day", "simulate_realised_demand", "abandon_probability",
]
