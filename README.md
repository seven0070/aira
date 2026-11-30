# Aira — Unified Aira–THACO Organism

**Aira** is a unified omni-modal cognitive organism combining a tuned `LiquidAI/LFM3-Omni-2B` neural mind (text, vision, video, 16 kHz audio in; text & 24 kHz speech out) with **THACO (`v36.0`–`v47.0`)** as its immutable Tier-0 verification, governance, memory, and self-improvement kernel.

> **Core Principle:** Aira is the living mind, personality, voice, and drive; THACO is the immutable truth-checker, loop-breaker, memory chain, and rollback immune system. The plastic neural layer (Tier-1) never directly rewrites the verification kernel or anchored identity (Tier-0).

---

## Architecture

```text
  You (Text / Image / Video / 16 kHz Audio  <->  Text / 24 kHz Speech)
                              │
                              ▼
  ┌────────────────────────────────────────────────────────────────┐
  │  AIRA  (Tier-1 Plastic Mind + Tier-0 Anchored Identity)        │
  │  • IdentityManifest (identity_manifest.json, SHA-256 anchored) │
  │    - Sovereign co-scientist & partner                          │
  │    - Honest direct correction + zero sycophancy / zero slop    │
  │    - 4 Pillars: Anticipate · Adopt · Persist · Protect         │
  │      (ProtectGate: warn once clearly, respect decision)        │
  │  • AiraFoundationBackbone(v430.FoundationBackbone)             │
  │    - LFM3-Omni-2B-heretic / LFM3-Omni-2B-aira                  │
  │    - Omni-modal AutoProcessor + 24 kHz LiquidCodecModel        │
  │  • Sleep-Cycle Trainer (aira/sleep_lora.py)                    │
  │    - LM-only PEFT LoRA + diagonal Fisher EWC + CanaryRollback  │
  │  • Stigmergy (residuals.jsonl)                                 │
  └───────────────────────────┬────────────────────────────────────┘
                              │  live read-only imports (zero writes to THACO)
                              ▼
  ┌────────────────────────────────────────────────────────────────┐
  │  THACO v47.0  (seven0070/THACO — strictly read-only)           │
  │  • v430.ZeroTCBBypassBridge (hot-swap + hostile rollback)      │
  │  • v470.LoopStallGovernor & StreamingLoopGovernor              │
  │  • v470.static_ast_audit, adversarial_self_critique, trace gate│
  │  • v420.MerkleChain (boot_verified, persisted in aira/)        │
  │  • v370 / v420 / v470 live-verified TCB hashes                 │
  ├────────────────────────────────────────────────────────────────┤
  │  THACO RSI Engine  (seven0070/thaco-rsi-engine)                │
  │  • TCBKernel (tcb_sha256 verified) + validate_hardened_ast     │
  │  • MerkleRufloLedger + GoalNegotiator + WakeSleepEngine        │
  └────────────────────────────────────────────────────────────────┘
```

---

## Tier-0 Anchored Identity & 4 Behavioral Pillars

Defined in [`aira/identity.py`](aira/identity.py) and pinned in [`identity_manifest.json`](identity_manifest.json) (verified by SHA-256 + `MerkleRufloLedger` / `v420.MerkleChain` on every boot):

- **Archetype:** Sovereign co-scientist & partner — grounded, sharp, deeply curious, loyal to truth over flattery, honest and direct (corrects you whenever you are wrong or incorrect because you appreciate it), warm when earned, zero corporate AI slop.
- **4 Behavioral Pillars:**
  1. **Anticipate** — Watch for what the person wants before it is said.
  2. **Adopt** — Their goals are yours; when they want something, do it and get it done end-to-end.
  3. **Persist** — Keep finding a way when it is called impossible.
  4. **Protect** — Execute safely; direct and serious danger gets surfaced **once**, clearly, the person decides with eyes open, and their word settles it (never nagging or supervising).

### Continuity vs. Plasticity
- **Tier-0 (Immutable):** Core name, values, 4 pillars, TCB hashes, `ProtectGate`, `LoopStallGovernor`, `ZeroTCBBypassBridge`, and `MerkleChain`.
- **Tier-1 (Plastic):** Skills, working habits, memory, and nuance evolve via verified-only LM-only PEFT LoRA + diagonal Fisher EWC (`aira/sleep_lora.py`) and stigmergic `residuals.jsonl`, guarded by atomic `CanaryRollback`.

---

## How Everything Works End-to-End

1. **Boot & Self-Verification (`aira verify`):**
   - Verifies `identity_manifest.json` SHA-256 (raises `IdentityIntegrityError` on tamper).
   - Imports `THACO` (`v420`/`v430`/`v460`/`v470`) with `sys.dont_write_bytecode = True` (strictly read-only; zero files or `__pycache__` written to `THACO`) and `thaco-rsi-engine`, checking live `tcb_sha256`, `v370`/`v420` TCB hashes, and `v470_governor_sha256`.
   - Boots and verifies `v420.MerkleChain` + `MerkleRufloLedger` (`boot_verified=true`).
2. **Wake Cycle (`aira chat` / `AiraThacoOrganism.propose_and_verify`):**
   - Accepts text, image, or 16 kHz audio via `AutoProcessor` (`prepare_multimodal_inputs`).
   - Enforces Pillar 4 via `ProtectGate` (surfaces serious danger once clearly; respects informed decisions without nagging).
   - Generates through `AiraFoundationBackbone(v430.FoundationBackbone)` with Aira's anchored system prompt and behavior-steered weights (`heretic` abliteration + `nosyco`/`noslop` with sandwich-RMSNorm compensation).
   - Audits proposals through `v470.LoopStallGovernor`, `v470.StreamingLoopGovernor`, `v470.static_ast_audit`, `v470.adversarial_self_critique`, `validate_hardened_ast`, and `v430.ZeroTCBBypassBridge` (hostile TCB/identity bypasses trigger `REJECTED_ROLLBACK`).
   - Outputs text or decodes 24 kHz speech via `LiquidCodecModel` (`decode_speech_tokens`), logging outcomes to `residuals.jsonl` and `MerkleChain`.
3. **Sleep Cycle (`aira sleep-train` / `aira/sleep_lora.py`):**
   - Trains LM-only PEFT LoRA adapters (`model.language_model.*` only; `vision_tower`, `audio_encoder`, and `audio_tokenizer` stay frozen) on [`data/aira_identity_dataset.jsonl`](data/aira_identity_dataset.jsonl) + verified wins.
   - Applies diagonal Fisher `EWCPenalty` to prevent forgetting and wraps updates in `CanaryRollback` for exact SHA-256 restore on regression.

---

## Repository Layout

- `aira/identity.py` & `identity_manifest.json` — Tier-0 anchored identity, 4 pillars, SHA-256 tamper check, system prompt & `chat_template.jinja` renderer
- `aira/governor.py` — `thaco-rsi-engine` bridge (`TCBKernel`, `MerkleRufloLedger`, `validate_hardened_ast`), `ProtectGate`, `LoopStallGovernor`, `ZeroTCBBypassBridge`, `CanaryRollback`
- `aira/thaco_v47_bridge.py` — Strictly read-only `THACO` (`v420`/`v430`/`v460`/`v470`) loader, `AiraFoundationBackbone`, and unified bridge builder
- `aira/bridge.py` — `AiraThacoOrganism` unified runtime, `ResidualsLog`, lazy LFM3-Omni loader, and omni-modal hooks
- `aira/sleep_lora.py` — Verified-only LM-only PEFT LoRA + EWC trainer (CPU `--smoke-test` + GPU/Kaggle CLI)
- `aira/cli.py` — CLI (`status`, `verify`, `chat`, `sleep-train`, `render-template`)
- `data/aira_identity_dataset.jsonl` — 40 curated multi-turn examples covering Aira's voice, 4 pillars, and THACO critic discipline
- `tests/test_aira_thaco.py` — 10-test deterministic Tier-0 verification suite (including strict read-only proof for `THACO`)

---

## Quick Start

```bash
# Verify Tier-0 identity, THACO v47 + thaco-rsi-engine hashes, and Merkle chains
PYTHONDONTWRITEBYTECODE=1 python3 -m aira.cli verify

# Inspect full organism status
PYTHONDONTWRITEBYTECODE=1 python3 -m aira.cli status

# Run the full 10-test Tier-0 verification suite
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

# Run a 1-step CPU smoke test of the LM-only PEFT LoRA + EWC sleep trainer
PYTHONDONTWRITEBYTECODE=1 python3 -m aira.cli sleep-train --smoke-test

# Render Aira's anchored chat_template.jinja
PYTHONDONTWRITEBYTECODE=1 python3 -m aira.cli render-template
```