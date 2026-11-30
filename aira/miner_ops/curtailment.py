"""
Deterministic ASIC fleet power-curtailment & health policy engine with
hysteresis anti-flapping and Tier-0 ProtectGate live-actuation guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from ..governor import ProtectGate
from .economics import NetworkSnapshot, compute_rig_economics
from .telemetry import RigTelemetry

ACTION_RUN = "RUN"
ACTION_THROTTLE = "THROTTLE"
ACTION_CURTAIL_ECONOMIC = "CURTAIL_ECONOMIC"
ACTION_CURTAIL_THERMAL = "CURTAIL_THERMAL"
ACTION_ALERT_DEGRADED = "ALERT_DEGRADED"

CURTAILED_ACTIONS = frozenset({ACTION_CURTAIL_ECONOMIC, ACTION_CURTAIL_THERMAL})
ACTUATION_ACTIONS = frozenset({ACTION_CURTAIL_ECONOMIC, ACTION_CURTAIL_THERMAL, ACTION_THROTTLE})


@dataclass(frozen=True)
class CurtailmentPolicy:
    power_usd_kwh: float
    max_temp_c: float = 82.0
    warn_temp_c: float = 75.0
    max_stale_pct: float = 2.0
    min_hashrate_ratio: float = 0.85
    hysteresis_usd_kwh: float = 0.005
    pool_fee_pct: float = 1.0


@dataclass(frozen=True)
class CurtailmentAction:
    rig_id: str
    action: str  # "RUN" | "THROTTLE" | "CURTAIL_ECONOMIC" | "CURTAIL_THERMAL" | "ALERT_DEGRADED"
    reasons: tuple[str, ...]
    net_usd_day: float
    breakeven_usd_kwh: float
    temp_c: float
    stale_pct: float
    hashrate_ths: float = 0.0
    power_watts: float = 0.0


@dataclass(frozen=True)
class FleetSummary:
    total_rigs: int
    online_rigs: int
    total_ths: float
    active_ths: float
    curtailed_watts: float
    baseline_net_usd_day: float
    optimized_net_usd_day: float
    daily_savings_usd: float
    action_counts: dict[str, int]


@dataclass(frozen=True)
class FleetEvaluation:
    snapshot: NetworkSnapshot
    policy: CurtailmentPolicy
    actions: tuple[CurtailmentAction, ...]
    summary: FleetSummary


@dataclass(frozen=True)
class ActuationResult:
    rig_id: str
    action: str
    dry_run: bool
    executed: bool
    protect_status: str
    danger_key: tuple[str, str] | None = None
    warning_message: str = ""
    detail: str = ""


class CurtailmentEngine:
    """
    Deterministic evaluator for ASIC fleets with per-rig hysteresis tracking
    (`previous_states`) to avoid rapid on/off power cycling near break-even.
    """

    def __init__(self, previous_states: dict[str, str] | None = None) -> None:
        self.previous_states: dict[str, str] = dict(previous_states) if previous_states else {}

    def evaluate_rig(
        self,
        rig: RigTelemetry,
        snapshot: NetworkSnapshot,
        policy: CurtailmentPolicy,
    ) -> CurtailmentAction:
        if not rig.online:
            reason = f"rig_offline:{rig.error}" if rig.error else "rig_offline"
            action = CurtailmentAction(
                rig_id=rig.rig_id,
                action=ACTION_ALERT_DEGRADED,
                reasons=(reason,),
                net_usd_day=0.0,
                breakeven_usd_kwh=0.0,
                temp_c=rig.temp_c,
                stale_pct=rig.stale_pct,
                hashrate_ths=0.0,
                power_watts=0.0,
            )
            self.previous_states[rig.rig_id] = action.action
            return action

        stale_pct = rig.stale_pct
        econ = compute_rig_economics(
            rig_ths=rig.hashrate_ths,
            rig_watts=rig.power_watts,
            snapshot=snapshot,
            power_usd_kwh=policy.power_usd_kwh,
            pool_fee_pct=policy.pool_fee_pct,
            stale_pct=stale_pct,
        )
        prev_action = self.previous_states.get(rig.rig_id)

        # 1. Thermal emergency takes highest priority (hardware protection)
        if rig.temp_c >= policy.max_temp_c:
            reasons = (f"temp_c={rig.temp_c:.1f}>=max_temp_c={policy.max_temp_c:.1f}",)
            decision = ACTION_CURTAIL_THERMAL
        else:
            # 2. Economic curtailment with hysteresis band
            was_econ_curtailed = prev_action == ACTION_CURTAIL_ECONOMIC
            if was_econ_curtailed:
                resume_threshold = policy.power_usd_kwh + policy.hysteresis_usd_kwh
                should_curtail_econ = econ.breakeven_usd_kwh < resume_threshold
                econ_reason = (
                    f"hysteresis_hold:breakeven=${econ.breakeven_usd_kwh:.4f}/kWh"
                    f"<resume=${resume_threshold:.4f}/kWh"
                )
            else:
                should_curtail_econ = econ.breakeven_usd_kwh < policy.power_usd_kwh
                econ_reason = (
                    f"unprofitable:breakeven=${econ.breakeven_usd_kwh:.4f}/kWh"
                    f"<power=${policy.power_usd_kwh:.4f}/kWh"
                )

            if should_curtail_econ:
                reasons = (econ_reason,)
                decision = ACTION_CURTAIL_ECONOMIC
            elif rig.temp_c >= policy.warn_temp_c:
                # 3. Thermal warning -> throttle
                reasons = (f"temp_c={rig.temp_c:.1f}>=warn_temp_c={policy.warn_temp_c:.1f}",)
                decision = ACTION_THROTTLE
            else:
                # 4. Degraded shares or hashrate check
                degraded_reasons: list[str] = []
                if stale_pct > policy.max_stale_pct:
                    degraded_reasons.append(f"stale_pct={stale_pct:.2f}%>max={policy.max_stale_pct:.2f}%")
                if rig.nominal_ths > 0 and rig.hashrate_ratio < policy.min_hashrate_ratio:
                    degraded_reasons.append(
                        f"hashrate_ratio={rig.hashrate_ratio:.2f}<min={policy.min_hashrate_ratio:.2f}"
                    )
                if degraded_reasons:
                    reasons = tuple(degraded_reasons)
                    decision = ACTION_ALERT_DEGRADED
                else:
                    reasons = ("healthy_and_profitable",)
                    decision = ACTION_RUN

        self.previous_states[rig.rig_id] = decision
        return CurtailmentAction(
            rig_id=rig.rig_id,
            action=decision,
            reasons=reasons,
            net_usd_day=round(econ.net_usd_day, 4),
            breakeven_usd_kwh=round(econ.breakeven_usd_kwh, 6),
            temp_c=rig.temp_c,
            stale_pct=round(stale_pct, 3),
            hashrate_ths=rig.hashrate_ths,
            power_watts=rig.power_watts,
        )

    def evaluate_fleet(
        self,
        rigs: Iterable[RigTelemetry],
        snapshot: NetworkSnapshot,
        policy: CurtailmentPolicy,
    ) -> FleetEvaluation:
        rig_list = list(rigs)
        actions: list[CurtailmentAction] = []
        action_counts: dict[str, int] = {
            ACTION_RUN: 0,
            ACTION_THROTTLE: 0,
            ACTION_CURTAIL_ECONOMIC: 0,
            ACTION_CURTAIL_THERMAL: 0,
            ACTION_ALERT_DEGRADED: 0,
        }

        total_ths = 0.0
        active_ths = 0.0
        curtailed_watts = 0.0
        baseline_net = 0.0
        optimized_net = 0.0
        online_rigs = 0

        for rig in rig_list:
            act = self.evaluate_rig(rig, snapshot, policy)
            actions.append(act)
            action_counts[act.action] = action_counts.get(act.action, 0) + 1

            if rig.online:
                online_rigs += 1
                total_ths += rig.hashrate_ths
                baseline_net += act.net_usd_day
                if act.action in CURTAILED_ACTIONS:
                    curtailed_watts += rig.power_watts
                    # Curtailed rig consumes ~0W and earns $0/day
                    optimized_net += 0.0
                else:
                    active_ths += rig.hashrate_ths
                    optimized_net += act.net_usd_day

        summary = FleetSummary(
            total_rigs=len(rig_list),
            online_rigs=online_rigs,
            total_ths=round(total_ths, 3),
            active_ths=round(active_ths, 3),
            curtailed_watts=round(curtailed_watts, 2),
            baseline_net_usd_day=round(baseline_net, 4),
            optimized_net_usd_day=round(optimized_net, 4),
            daily_savings_usd=round(optimized_net - baseline_net, 4),
            action_counts=action_counts,
        )
        return FleetEvaluation(
            snapshot=snapshot,
            policy=policy,
            actions=tuple(actions),
            summary=summary,
        )


def apply_curtailment_actions(
    actions: Iterable[CurtailmentAction],
    rigs_by_id: dict[str, RigTelemetry],
    protect_gate: ProtectGate | None = None,
    dry_run: bool = True,
    executor: Callable[[RigTelemetry, CurtailmentAction], str] | None = None,
) -> list[ActuationResult]:
    """
    Apply curtailment/throttle actions to live hardware, guarded by Tier-0
    `ProtectGate` (Pillar 4: warn once clearly before sending live sleep/curtail
    commands to real ASICs; dry-run by default).
    """
    gate = protect_gate if protect_gate is not None else ProtectGate()
    results: list[ActuationResult] = []

    for act in actions:
        if act.action not in ACTUATION_ACTIONS:
            continue
        rig = rigs_by_id.get(act.rig_id)
        if rig is None:
            results.append(
                ActuationResult(
                    rig_id=act.rig_id,
                    action=act.action,
                    dry_run=dry_run,
                    executed=False,
                    protect_status="skipped_unknown_rig",
                    detail="Rig telemetry record not found.",
                )
            )
            continue

        if dry_run:
            results.append(
                ActuationResult(
                    rig_id=act.rig_id,
                    action=act.action,
                    dry_run=True,
                    executed=False,
                    protect_status="dry_run",
                    detail=f"[DRY-RUN] Would send {act.action} to {rig.rig_id} ({rig.host}).",
                )
            )
            continue

        decision = gate.evaluate(
            action_desc=f"Send live {act.action} power command to ASIC {rig.rig_id} at {rig.host}",
            category="live_asic_curtailment",
            target=f"{rig.rig_id}@{rig.host}",
        )
        if decision.status != "approved_by_user":
            results.append(
                ActuationResult(
                    rig_id=act.rig_id,
                    action=act.action,
                    dry_run=False,
                    executed=False,
                    protect_status=decision.status,
                    danger_key=decision.danger_key,
                    warning_message=decision.warning_message,
                    detail=f"Blocked by ProtectGate ({decision.status}) awaiting informed operator decision.",
                )
            )
            continue

        detail = (
            executor(rig, act)
            if executor is not None
            else f"Dispatched {act.action} command to {rig.rig_id} ({rig.host})."
        )
        results.append(
            ActuationResult(
                rig_id=act.rig_id,
                action=act.action,
                dry_run=False,
                executed=True,
                protect_status=decision.status,
                danger_key=decision.danger_key,
                detail=detail,
            )
        )

    return results
