"""
Aira Miner Ops: stdlib-only Bitcoin ASIC telemetry, PoW economics, Stratum v1
latency probing, and deterministic power-curtailment engine.
"""

from .curtailment import (
    ACTION_ALERT_DEGRADED,
    ACTION_CURTAIL_ECONOMIC,
    ACTION_CURTAIL_THERMAL,
    ACTION_RUN,
    ACTION_THROTTLE,
    ACTUATION_ACTIONS,
    CURTAILED_ACTIONS,
    ActuationResult,
    CurtailmentAction,
    CurtailmentEngine,
    CurtailmentPolicy,
    FleetEvaluation,
    FleetSummary,
    apply_curtailment_actions,
)
from .economics import (
    ASIC_PROFILES,
    DEFAULT_FALLBACK_SNAPSHOT,
    ASICProfile,
    Hashprice,
    NetworkSnapshot,
    RigEconomics,
    compute_hashprice,
    compute_rig_economics,
    fetch_live_network_snapshot,
)
from .telemetry import (
    RigTelemetry,
    StratumProbeResult,
    probe_stratum_v1,
    query_bitaxe_http,
    query_cgminer_tcp,
    simulate_fleet,
)

__all__ = [
    "ACTION_ALERT_DEGRADED",
    "ACTION_CURTAIL_ECONOMIC",
    "ACTION_CURTAIL_THERMAL",
    "ACTION_RUN",
    "ACTION_THROTTLE",
    "ACTUATION_ACTIONS",
    "ASICProfile",
    "ASIC_PROFILES",
    "ActuationResult",
    "CURTAILED_ACTIONS",
    "CurtailmentAction",
    "CurtailmentEngine",
    "CurtailmentPolicy",
    "DEFAULT_FALLBACK_SNAPSHOT",
    "FleetEvaluation",
    "FleetSummary",
    "Hashprice",
    "NetworkSnapshot",
    "RigEconomics",
    "RigTelemetry",
    "StratumProbeResult",
    "apply_curtailment_actions",
    "compute_hashprice",
    "compute_rig_economics",
    "fetch_live_network_snapshot",
    "probe_stratum_v1",
    "query_bitaxe_http",
    "query_cgminer_tcp",
    "simulate_fleet",
]
