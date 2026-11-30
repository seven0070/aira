"""
Command-line interface for the unified Aira-THACO organism.

Commands:
- `aira status`
- `aira verify`
- `aira chat --prompt "..."`
- `aira sleep-train [--smoke-test] ...`
- `aira render-template [--output ...]`
- `aira miner-ops --power-kwh 0.08 --simulate [--json]`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bridge import AiraThacoOrganism, resolve_default_model_path
from .identity import DEFAULT_MANIFEST_PATH, PINNED_IDENTITY_SHA256, IdentityManifest, default_aira_manifest
from .miner_ops.cli import configure_miner_ops_parser, run_miner_ops_cli
from .sleep_lora import load_verified_jsonl_dataset, run_sleep_lora_training

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "aira_identity_dataset.jsonl"


def _cmd_status(args: argparse.Namespace) -> int:
    org = AiraThacoOrganism(
        db_path=args.db,
        residuals_path=args.residuals,
        model_path=args.model_path,
        anchor_on_init=False,
    )
    info = {
        "name": org.manifest.name,
        "version": org.manifest.version,
        "archetype": org.manifest.archetype,
        "pillars": [p.name for p in org.manifest.pillars],
        "tcb_sha256": org.tcb_sha256,
        "identity_sha256": org.identity_sha256,
        "merkle_chain_ok": bool(org.ledger.verify_chain()),
        "residuals_count": len(org.residuals.read_all()),
        "model_path": str(org.model_path),
        "model_exists": org.model_path.exists(),
        "thaco_v47_enabled": org.v47_bridge is not None,
    }
    if org.v47_bridge is not None:
        info.update(org.v47_bridge.verify())
    print(json.dumps(info, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    org = AiraThacoOrganism(
        db_path=args.db,
        residuals_path=args.residuals,
        model_path=args.model_path,
        anchor_on_init=True,
    )
    tier0 = org.verify_tier0()
    manifest_disk_ok = False
    if DEFAULT_MANIFEST_PATH.exists():
        IdentityManifest.load_and_verify(DEFAULT_MANIFEST_PATH, expected_sha256=PINNED_IDENTITY_SHA256)
        manifest_disk_ok = True

    dataset_count = 0
    if DEFAULT_DATASET_PATH.exists():
        dataset_count = len(load_verified_jsonl_dataset(DEFAULT_DATASET_PATH))

    report = {
        "ok": True,
        "tier0": tier0,
        "manifest_disk_verified": manifest_disk_ok,
        "verified_dataset_records": dataset_count,
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    org = AiraThacoOrganism(
        db_path=args.db,
        residuals_path=args.residuals,
        model_path=args.model_path,
        remote_url=args.remote_url,
        anchor_on_init=True,
    )
    if args.prompt and not args.interactive:
        resp = org.propose_and_verify(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "status": resp.status,
                        "text": resp.text,
                        "backend": org.remote_url or str(org.model_path),
                        "tcb_sha256": resp.tcb_sha256,
                        "identity_sha256": resp.identity_sha256,
                        "ledger_entry_hash": resp.ledger_entry_hash,
                    },
                    indent=2,
                )
            )
        else:
            print(resp.text)
        return 0

    backend_label = org.remote_url or str(org.model_path)
    print(f"Aira-THACO interactive chat ({backend_label}) — commands: /status, /verify, /clear, /exit")
    history: list[dict[str, str]] = []
    while True:
        try:
            user_text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            break
        if user_text == "/clear":
            history.clear()
            print("Aira > Conversation history cleared.")
            continue
        if user_text == "/verify":
            print(json.dumps(org.verify_tier0(), indent=2))
            continue
        if user_text == "/status":
            print(
                json.dumps(
                    {
                        "identity_sha256": org.identity_sha256,
                        "tcb_sha256": org.tcb_sha256,
                        "backend": backend_label,
                        "turns": len(history) // 2,
                    },
                    indent=2,
                )
            )
            continue
        resp = org.propose_and_verify(
            user_text,
            history=history,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(f"Aira > {resp.text}")
        if resp.status == "ok":
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": resp.text})
    return 0


def _cmd_sleep_train(args: argparse.Namespace) -> int:
    report = run_sleep_lora_training(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        model_path=args.model_path,
        epochs=args.epochs,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        ewc_lambda=args.ewc_lambda,
        max_length=args.max_length,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(report.__dict__, indent=2))
    return 0


def _cmd_render_template(args: argparse.Namespace) -> int:
    manifest = (
        IdentityManifest.load_and_verify(DEFAULT_MANIFEST_PATH, expected_sha256=PINNED_IDENTITY_SHA256)
        if DEFAULT_MANIFEST_PATH.exists()
        else default_aira_manifest()
    )
    base_tpl = args.base_template
    if base_tpl is None:
        candidate = resolve_default_model_path(args.model_path) / "chat_template.jinja"
        if candidate.exists():
            base_tpl = str(candidate)
    rendered = manifest.render_chat_template(base_template_path=base_tpl)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
        print(f"Wrote rendered chat template to {args.output}")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aira", description="Aira-THACO unified organism CLI")
    parser.add_argument("--db", default="aira_merkle_ledger.sqlite", help="SQLite Merkle ledger path")
    parser.add_argument("--residuals", default="residuals.jsonl", help="Stigmergic residuals.jsonl path")
    parser.add_argument("--model-path", default=None, help="Override LFM3-Omni model directory")

    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show Tier-0 identity, TCB, ledger, and model status")
    p_status.set_defaults(func=_cmd_status)

    p_verify = sub.add_parser("verify", help="Verify Tier-0 TCB, identity manifest, Merkle chain, and dataset")
    p_verify.set_defaults(func=_cmd_verify)

    p_chat = sub.add_parser("chat", help="Run single-turn or interactive Aira-THACO chat")
    p_chat.add_argument("--prompt", default=None, help="Single-turn user prompt (omit for interactive REPL)")
    p_chat.add_argument("--remote-url", default=None, help="Remote OpenAI-compatible server URL (or AIRA_REMOTE_URL)")
    p_chat.add_argument("-i", "--interactive", action="store_true", help="Force interactive multi-turn chat loop")
    p_chat.add_argument("--max-new-tokens", type=int, default=256)
    p_chat.add_argument("--temperature", type=float, default=0.2)
    p_chat.add_argument("--json", action="store_true", help="Emit structured JSON response")
    p_chat.set_defaults(func=_cmd_chat)

    p_sleep = sub.add_parser("sleep-train", help="Run verified-only Tier-1 Sleep LoRA + EWC training")
    p_sleep.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    p_sleep.add_argument("--output-dir", default="adapters/aira_sleep_lora")
    p_sleep.add_argument("--epochs", type=int, default=1)
    p_sleep.add_argument("--lr", type=float, default=1e-4)
    p_sleep.add_argument("--lora-r", type=int, default=8)
    p_sleep.add_argument("--lora-alpha", type=int, default=16)
    p_sleep.add_argument("--ewc-lambda", type=float, default=0.4)
    p_sleep.add_argument("--max-length", type=int, default=512)
    p_sleep.add_argument("--smoke-test", action="store_true")
    p_sleep.set_defaults(func=_cmd_sleep_train)

    p_tpl = sub.add_parser("render-template", help="Render Aira-anchored LFM3-Omni chat_template.jinja")
    p_tpl.add_argument("--base-template", default=None, help="Optional upstream chat_template.jinja path")
    p_tpl.add_argument("--output", default=None, help="Optional output file path")
    p_tpl.set_defaults(func=_cmd_render_template)

    p_miner = sub.add_parser("miner-ops", help="Run ASIC telemetry, Stratum v1 probe, and power-curtailment engine")
    configure_miner_ops_parser(p_miner)
    p_miner.set_defaults(func=run_miner_ops_cli)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
