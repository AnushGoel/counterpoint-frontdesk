"""**HAND-OFF 3 (Bayesian network -> planner)** and **HAND-OFF 6 (sequencer -> BN)**.

``DemandEstimator.report`` turns a scenario into one :class:`DemandPosterior`
per item. The planner consumes ``p_stockout`` to re-weight its restock goals,
which is the point at which probabilistic reasoning actually changes a
decision rather than decorating a dashboard.

``DemandEstimator.abandon_risk`` is the reverse direction: once the A*
sequencer has produced a quoted wait, that wait is fed back in as evidence to
estimate the chance the customer walks.
"""

from __future__ import annotations

from typing import Mapping

from ..contracts import DemandPosterior, DemandReport, ItemProfile, Scenario
from .build import (
    cover_band,
    cover_node,
    demand_node,
    load_priors,
    stockout_node,
    wait_band,
)
from .network import BayesNetwork

__all__ = ["DemandEstimator", "queue_band"]


def queue_band(depth: int, priors: Mapping) -> str:
    bands = priors["bands"]["queue_depth"]
    if depth < bands["short_below"]:
        return "short"
    if depth < bands["medium_below"]:
        return "medium"
    return "long"


class DemandEstimator:
    """Runs the network against a scenario and emits the planner's input."""

    def __init__(
        self,
        network: BayesNetwork,
        profiles: Mapping[str, ItemProfile],
        priors: Mapping | None = None,
        *,
        method: str = "variable_elimination",
    ) -> None:
        self.network = network
        self.profiles = dict(profiles)
        self.priors = priors or load_priors()
        self.method = method
        self._representative = self.priors["demand_units_representative"]

    # -- evidence assembly --------------------------------------------------
    def evidence_for(self, scenario: Scenario) -> dict[str, str]:
        """Scenario -> network evidence, including a cover band per item.

        The live case count enters here. An item the scenario says nothing
        about keeps its prior, which is the honest behaviour: no observation
        means no update, not an assumption of plenty.
        """
        evidence = dict(scenario.evidence())
        evidence["QueueDepth"] = queue_band(scenario.queue_depth, self.priors)
        for item_id, profile in self.profiles.items():
            if item_id not in scenario.stock:
                continue
            evidence[cover_node(item_id)] = cover_band(
                scenario.stock[item_id], profile.par_level, self.priors
            )
        return evidence

    # -- HAND-OFF 3 ---------------------------------------------------------
    def report(self, scenario: Scenario, *, samples: int = 0) -> DemandReport:
        """Posteriors for every item, plus queue-level beliefs.

        ``samples > 0`` switches to likelihood weighting, which Part 2
        uses to show the approximate method converging on the exact answer.
        """
        evidence = self.evidence_for(scenario)
        # QueueDepth is observed, so FootTraffic must be queried without it
        # being treated as a query variable; it is reported for the UI only.
        traffic_evidence = {
            k: v for k, v in evidence.items() if k != "FootTraffic"
        }

        posteriors: dict[str, DemandPosterior] = {}
        for item_id in self.profiles:
            demand = self._infer(demand_node(item_id), evidence, samples)
            stockout = self._infer(stockout_node(item_id), evidence, samples)
            expected = sum(
                probability * float(self._representative[level])
                for level, probability in demand.items()
            )
            posteriors[item_id] = DemandPosterior(
                item_id=item_id,
                demand_distribution=demand,
                p_stockout=stockout["yes"],
                expected_units=expected,
            )

        traffic = self._infer("FootTraffic", traffic_evidence, samples)
        abandon = self._infer("Abandon", evidence, samples)

        return DemandReport(
            posteriors=posteriors,
            p_abandon=abandon["yes"],
            foot_traffic=traffic,
            inference_method=(
                "likelihood_weighting" if samples else "variable_elimination"
            ),
        )

    # -- HAND-OFF 6 ---------------------------------------------------------
    def abandon_risk(self, scenario: Scenario, quoted_wait_seconds: float) -> float:
        """P(customer abandons | queue depth, quoted wait from the A* schedule)."""
        evidence = self.evidence_for(scenario)
        evidence["QuotedWait"] = wait_band(quoted_wait_seconds, self.priors)
        return self._infer("Abandon", evidence, 0)["yes"]

    # -- internals ----------------------------------------------------------
    def _infer(
        self, target: str, evidence: Mapping[str, str], samples: int
    ) -> dict[str, float]:
        usable = {k: v for k, v in evidence.items() if k != target and k in self.network}
        if samples:
            return self.network.likelihood_weighting(
                target, usable, samples=samples
            ).distribution
        return self.network.query(target, usable).distribution
