"""
Command-line interface for Aira Miner Ops (telemetry, Stratum probing, and
economic/thermal power curtailment).

Usable standalone (`python3 -m aira.miner_ops.cli ...`) or as a subcommand
of `aira` (`python3 -m aira.cli miner-ops ...`).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Any

from ..governor import ProtectGate
from .curtailment import (
    CurtailmentEngine,
    CurtailmentPolicy,
    FleetEvaluation,
    apply_curtailment_actions,
)
from .economics import (
    DEFAULT_FALLBACK_SNAPSHOT,
    NetworkSnapshot,
    compute_hashprice,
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


def _parse_host_port(spec: str, default_port: int) -> tuple[str, int]:
    text = spec.strip()
    if ":" in text and not text.endswith("]"):
        host, port_str = text.rsplit(":", 1)
        return host, int(port_str)
    return text, default_port


def configure_miner_ops_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--power-kwh",
        type=float,
        default=0.08,
        help="Electricity tariff in USD/kWh (default: 0.08)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run against deterministic 6-rig simulated ASIC fleet",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for --simulate (default: 42)",
    )
    parser.add_argument(
        "--live-network",
        action="store_true",
        help="Fetch live BTC price and difficulty from mempool.space / CoinGecko",
    )
    parser.add_argument("--btc-price", type=float, default=None, help="Override BTC/USD spot price")
    parser.add_argument("--difficulty", type=float, default=None, help="Override Bitcoin network difficulty")
    parser.add_argument("--max-temp", type=float, default=82.0, help="Thermal curtailment cutoff in °C (default: 82.0)")
    parser.add_argument("--warn-temp", type=float, default=75.0, help="Thermal throttle threshold in °C (default: 75.0)")
    parser.add_argument("--max-stale", type=float, default=2.0, help="Max stale share percentage before alert (default: 2.0)")
    parser.add_argument(
        "--min-hashrate-ratio",
        type=float,
        default=0.85,
        help="Minimum hashrate / nominal ratio before degraded alert (default: 0.85)",
    )
    parser.add_argument(
        "--hysteresis",
        type=float,
        default=0.005,
        help="Economic curtailment hysteresis band in USD/kWh (default: 0.005)",
    )
    parser.add_argument("--pool-fee", type=float, default=1.0, help="Mining pool fee percentage (default: 1.0)")
    parser.add_argument(
        "--cgminer",
        action="append",
        default=[],
        metavar="HOST[:PORT]",
        help="Query CGMiner / Braiins OS+ / LuxOS ASIC TCP endpoint (default port 4028)",
    )
    parser.add_argument(
        "--bitaxe",
        action="append",
        default=[],
        metavar="HOST[:PORT]",
        help="Query Bitaxe / AxeOS HTTP endpoint (default port 80)",
    )
    parser.add_argument(
        "--probe-stratum",
        action="append",
        default=[],
        metavar="HOST[:PORT]",
        help="Probe Stratum v1 TCP endpoint latency (default port 3333)",
    )
    parser.add_argument("--timeout", type=float, default=3.0, help="Network timeout in seconds (default: 3.0)")
    parser.add_argument(
        "--apply-live",
        action="store_true",
        help="Attempt live actuation guarded by Tier-0 ProtectGate (dry-run by default)",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    return parser


def _resolve_snapshot(args: argparse.Namespace) -> NetworkSnapshot:
    base = fetch_live_network_snapshot(timeout=args.timeout) if args.live_network else DEFAULT_FALLBACK_SNAPSHOT
    btc_price = args.btc_price if args.btc_price is not None else base.btc_price_usd
    difficulty = args.difficulty if args.difficulty is not None else base.difficulty
    source = base.source
    if args.btc_price is not None or args.difficulty is not None:
        source = f"{source}+cli_override"
    return NetworkSnapshot(
        btc_price_usd=btc_price,
        difficulty=difficulty,
        block_subsidy_btc=base.block_subsidy_btc,
        avg_tx_fees_btc=base.avg_tx_fees_btc,
        source=source,
        fetched_at=base.fetched_at,
    )


def _format_human_report(
    evaluation: FleetEvaluation,
    rigs: list[RigTelemetry],
    stratum_probes: list[StratumProbeResult],
    actuations: list[Any],
) -> str:
    hp = compute_hashprice(evaluation.snapshot)
    s = evaluation.summary
    rigs_by_id = {r.rig_id: r for r in rigs}
    lines: list[str] = [
        "=== Aira Miner Ops — Fleet Telemetry & Curtailment Report ===",
        (
            f"Network: BTC=${evaluation.snapshot.btc_price_usd:,.2f} | "
            f"Diff={evaluation.snapshot.difficulty / 1e12:.2f}T | "
            f"Hashprice=${hp.usd_per_th_day:.4f}/TH/day ({hp.sats_per_th_day:.1f} sats/TH/day) "
            f"[{evaluation.snapshot.source}]"
        ),
        (
            f"Policy:  Power=${evaluation.policy.power_usd_kwh:.4f}/kWh | "
            f"MaxTemp={evaluation.policy.max_temp_c:.1f}C | "
            f"WarnTemp={evaluation.policy.warn_temp_c:.1f}C | "
            f"MaxStale={evaluation.policy.max_stale_pct:.1f}% | "
            f"PoolFee={evaluation.policy.pool_fee_pct:.1f}%"
        ),
        "",
        f"{'RIG ID':<16} {'MODEL':<19} {'TH/s':>7} {'WATTS':>6} {'TEMP':>6} {'STALE':>6} {'BE $/kWh':>9} {'NET $/d':>9} {'ACTION':<18} REASONS",
        "-" * 124,
    ]
    for act in evaluation.actions:
        rig = rigs_by_id.get(act.rig_id)
        model = rig.model if rig else "-"
        lines.append(
            f"{act.rig_id:<16} {model:<19} {act.hashrate_ths:>7.2f} {act.power_watts:>6.0f} "
            f"{act.temp_c:>5.1f}C {act.stale_pct:>5.2f}% {act.breakeven_usd_kwh:>9.4f} "
            f"{act.net_usd_day:>+9.2f} {act.action:<18} {', '.join(act.reasons)}"
        )

    lines.extend(
        [
            "-" * 124,
            (
                f"Fleet Summary: {s.online_rigs}/{s.total_rigs} online | "
                f"Active={s.active_ths:.2f}/{s.total_ths:.2f} TH/s | "
                f"Curtailed={s.curtailed_watts:.0f} W"
            ),
            (
                f"Economics:     Baseline=${s.baseline_net_usd_day:+.2f}/day -> "
                f"Optimized=${s.optimized_net_usd_day:+.2f}/day | "
                f"Daily Savings=${s.daily_savings_usd:+.2f}/day"
            ),
        ]
    )

    if stratum_probes:
        lines.append("")
        lines.append("Stratum v1 Probes:")
        for p in stratum_probes:
            if p.reachable:
                lines.append(
                    f"  {p.host}:{p.port} OK | connect={p.connect_ms:.2f}ms | "
                    f"subscribe_rtt={p.subscribe_rtt_ms:.2f}ms | extranonce1={p.extranonce1}"
                )
            else:
                lines.append(f"  {p.host}:{p.port} FAIL | error={p.error}")

    if actuations:
        lines.append("")
        lines.append("Actuation Plan:")
        for res in actuations:
            lines.append(f"  {res.rig_id} [{res.action}] ({res.protect_status}): {res.detail}")
            if res.warning_message:
                lines.append(f"    WARNING: {res.warning_message}")

    return "\n".join(lines)


def run_miner_ops_cli(args: argparse.Namespace) -> int:
    rigs: list[RigTelemetry] = []

    use_simulate = bool(args.simulate) or (not args.cgminer and not args.bitaxe)
    if use_simulate:
        rigs.extend(simulate_fleet(seed=args.seed))

    for spec in args.cgminer:
        host, port = _parse_host_port(spec, 4028)
        rigs.append(query_cgminer_tcp(host, port=port, timeout=args.timeout))

    for spec in args.bitaxe:
        host, port = _parse_host_port(spec, 80)
        rigs.append(query_bitaxe_http(host, port=port, timeout=args.timeout))

    stratum_probes: list[StratumProbeResult] = []
    for spec in args.probe_stratum:
        host, port = _parse_host_port(spec, 3333)
        stratum_probes.append(probe_stratum_v1(host, port=port, timeout=args.timeout))

    snapshot = _resolve_snapshot(args)
    policy = CurtailmentPolicy(
        power_usd_kwh=args.power_kwh,
        max_temp_c=args.max_temp,
        warn_temp_c=args.warn_temp,
        max_stale_pct=args.max_stale,
        min_hashrate_ratio=args.min_hashrate_ratio,
        hysteresis_usd_kwh=args.hysteresis,
        pool_fee_pct=args.pool_fee,
    )

    engine = CurtailmentEngine()
    evaluation = engine.evaluate_fleet(rigs, snapshot, policy)

    rigs_by_id = {r.rig_id: r for r in rigs}
    actuations = apply_curtailment_actions(
        evaluation.actions,
        rigs_by_id,
        protect_gate=ProtectGate(),
        dry_run=not bool(args.apply_live),
    )

    if args.json:
        hp = compute_hashprice(snapshot)
        payload = {
            "snapshot": asdict(snapshot),
            "hashprice": asdict(hp),
            "policy": asdict(policy),
            "rigs": [asdict(r) for r in rigs],
            "actions": [asdict(a) for a in evaluation.actions],
            "summary": asdict(evaluation.summary),
            "stratum_probes": [asdict(p) for p in stratum_probes],
            "actuations": [asdict(a) for a in actuations],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_human_report(evaluation, rigs, stratum_probes, actuations))

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aira-miner-ops",
        description="Aira Miner Ops — ASIC telemetry, Stratum v1 probe, and power curtailment CLI",
    )
    return configure_miner_ops_parser(parser)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_miner_ops_cli(args)


if __name__ == "__main__":
    sys.exit(main())
