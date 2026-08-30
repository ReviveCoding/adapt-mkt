"""Full BSSA posterior-aware, risk-sensitive receding-horizon policy."""

from __future__ import annotations

from adapt_mkt.optimization.planner import PlannerConfig
from adapt_mkt.policies.base import FloatArray
from adapt_mkt.policies.baselines import _MPCPolicy


class BSSA(_MPCPolicy):
    """Posterior-aware receding-horizon stochastic MPC with downside/churn control."""

    name = "BSSA"

    def __init__(
        self, planner_config: PlannerConfig, decay: FloatArray, saturation_half: FloatArray
    ) -> None:
        if planner_config.horizon <= 1:
            raise ValueError("full BSSA requires a planning horizon greater than one")
        if planner_config.risk_weight <= 0 or planner_config.churn_weight <= 0:
            raise ValueError("full BSSA requires positive risk and churn weights")
        if not planner_config.posterior_scenarios or not planner_config.dynamic_transition:
            raise ValueError("full BSSA requires posterior scenarios and dynamic transitions")
        super().__init__(planner_config, decay, saturation_half)


class BSSAAblation(_MPCPolicy):
    """One-toggle planner used only for controlled BSSA component contrasts."""

    def __init__(
        self,
        toggle: str,
        planner_config: PlannerConfig,
        decay: FloatArray,
        saturation_half: FloatArray,
    ) -> None:
        self.name = f"BSSA_ablation_{toggle}"
        super().__init__(planner_config, decay, saturation_half)
