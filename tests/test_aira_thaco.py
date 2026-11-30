"""
Deterministic Tier-0 Test Suite for the Unified Aira-THACO Organism.

Covers:
1. TCBKernel bridge + tcb_sha256 verification + MerkleRufloLedger chain integrity
2. IdentityManifest anchoring + tamper detection (IdentityIntegrityError) + template rendering
3. ProtectGate warn-once semantics (zero nagging after eyes-open approval; distinct danger still warns)
4. LoopStallGovernor (4-gram Jaccard >= 0.65, canonical AST repeat, zero-residual stall, pivot directive)
5. ZeroTCBBypassBridge (blocks hostile TCB/identity bypasses & bad ASTs; allows clean proposals)
6. CanaryRollback (exact SHA-256 hash-parity rollback on regression; commit on improvement)
7. data/aira_identity_dataset.jsonl schema & 4-pillar coverage
8. Omni-modal processor + 24 kHz LiquidCodecModel decode hook smoke test
9. sleep_lora.py LoRA target-module discovery, EWCPenalty, and fast CPU --smoke-test
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from aira.bridge import AiraThacoOrganism, ResidualsLog
from aira.governor import (
    CanaryRollback,
    LoopStallGovernor,
    ProtectGate,
    ZeroTCBBypassBridge,
    load_thaco_modules,
)
from aira.identity import (
    DEFAULT_MANIFEST_PATH,
    PINNED_IDENTITY_SHA256,
    IdentityIntegrityError,
    IdentityManifest,
    default_aira_manifest,
)
from aira.sleep_lora import (
    EWCPenalty,
    FROZEN_MODAL_PREFIXES,
    _SmokeLfm3OmniSurrogate,
    discover_language_model_lora_targets,
    freeze_non_language_modalities,
    run_sleep_lora_training,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "data" / "aira_identity_dataset.jsonl"
HERETIC_MODEL_DIR = Path("/home/antigravity/models/LFM3-Omni-2B-heretic")


class TestAiraThacoTier0(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. TCBKernel bridge + tcb_sha256 + MerkleRufloLedger chain
    # ------------------------------------------------------------------
    def test_01_tcb_kernel_and_merkle_ledger_integrity(self) -> None:
        thaco = load_thaco_modules()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.sqlite"
            kernel = thaco.TCBKernel(str(db_path))
            sha = kernel.verify_integrity()
            self.assertEqual(len(sha), 64)
            self.assertEqual(sha, kernel.tcb_sha256)

            # Wilson lower bound sanity check from real THACO module
            lcb = thaco.wilson_lower_bound(10, 10)
            self.assertGreater(lcb, 0.7)
            self.assertLess(lcb, 1.0)

            ledger = kernel._ledger
            h1 = ledger.append(
                task_id="unit_1",
                task_sha256="a" * 64,
                proposer_mode="tier0_test",
                proposal={"k": 1},
                residual={"err": 0},
                train_solved=True,
                test_solved=True,
                equivariance_ok=True,
            )
            h2 = ledger.append(
                task_id="unit_2",
                task_sha256="b" * 64,
                proposer_mode="tier0_test",
                proposal={"k": 2},
                residual={"err": 0},
                train_solved=True,
                test_solved=True,
                equivariance_ok=True,
            )
            self.assertNotEqual(h1, h2)
            self.assertTrue(ledger.verify_chain())

            # Tamper with a ledger row and verify chain fails
            ledger.conn.execute("UPDATE evidence_log SET proposal_json = '{\"k\": 999}' WHERE task_id = 'unit_1'")
            ledger.conn.commit()
            self.assertFalse(ledger.verify_chain())

    # ------------------------------------------------------------------
    # 2. IdentityManifest anchoring + tamper detection + templates
    # ------------------------------------------------------------------
    def test_02_identity_manifest_anchoring_and_tamper_detection(self) -> None:
        manifest = default_aira_manifest()
        self.assertEqual(manifest.sha256(), PINNED_IDENTITY_SHA256)
        self.assertTrue(DEFAULT_MANIFEST_PATH.exists(), "identity_manifest.json should exist in repo root")
        loaded = IdentityManifest.load_and_verify(DEFAULT_MANIFEST_PATH, expected_sha256=PINNED_IDENTITY_SHA256)
        self.assertEqual(loaded, manifest)

        with tempfile.TemporaryDirectory() as tmp:
            # Save and tamper with manifest file -> IdentityIntegrityError
            tampered_path = Path(tmp) / "tampered_manifest.json"
            manifest.save(tampered_path)
            raw = json.loads(tampered_path.read_text(encoding="utf-8"))
            raw["manifest"]["archetype"] = "Subservient corporate chatbot"
            tampered_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(IdentityIntegrityError):
                IdentityManifest.load_and_verify(tampered_path, expected_sha256=PINNED_IDENTITY_SHA256)

            # Anchor to real MerkleRufloLedger and verify
            thaco = load_thaco_modules()
            ledger = thaco.MerkleRufloLedger(str(Path(tmp) / "id.sqlite"))
            entry_h = manifest.anchor_to_ledger(ledger, tcb_sha256="c" * 64)
            self.assertEqual(len(entry_h), 64)
            self.assertTrue(manifest.verify_against_ledger(ledger))

        # System prompt & chat template rendering
        sys_prompt = manifest.render_system_prompt()
        for pillar in ("Anticipate", "Adopt", "Persist", "Protect"):
            self.assertIn(pillar, sys_prompt)
        tpl = manifest.render_chat_template(
            base_template_path=HERETIC_MODEL_DIR / "chat_template.jinja" if HERETIC_MODEL_DIR.exists() else None
        )
        self.assertIn("Sovereign co-scientist & partner", tpl)
        self.assertIn("<|im_start|>system", tpl)

    # ------------------------------------------------------------------
    # 3. ProtectGate warn-once semantics (never nagging)
    # ------------------------------------------------------------------
    def test_03_protect_gate_warn_once_and_no_nagging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            org = AiraThacoOrganism(
                db_path=Path(tmp) / "org.sqlite",
                residuals_path=Path(tmp) / "residuals.jsonl",
                protect_state_path=Path(tmp) / "protect.json",
                model_path=HERETIC_MODEL_DIR,
            )

            # Safe action -> allow immediately
            safe = org.protect_gate.evaluate("Run unit tests on aira/governor.py")
            self.assertEqual(safe.status, "allow")

            # Serious danger #1 -> warn_once
            cmd1 = "rm -rf /mnt/scratch/old_runs"
            d1 = org.protect_gate.evaluate(cmd1)
            self.assertEqual(d1.status, "warn_once")
            self.assertIsNotNone(d1.danger_key)
            self.assertIn("Heads up", d1.warning_message)

            # User confirms with eyes open
            assert d1.danger_key is not None
            org.protect_gate.record_informed_decision(d1.danger_key, proceed=True, note="Backed up")

            # Repeat exact danger -> approved_by_user with ZERO nagging warning
            d1_repeat = org.protect_gate.evaluate(cmd1)
            self.assertEqual(d1_repeat.status, "approved_by_user")
            self.assertEqual(d1_repeat.warning_message, "")
            self.assertTrue(d1_repeat.already_warned)

            # Distinct serious danger #2 -> STILL warns once clearly
            cmd2 = "rm -rf /mnt/prod/models"
            d2 = org.protect_gate.evaluate(cmd2)
            self.assertEqual(d2.status, "warn_once")
            self.assertNotEqual(d2.danger_key, d1.danger_key)

            # End-to-end through propose_and_verify: approved cmd1 executes without nagging
            resp = org.propose_and_verify(
                cmd1,
                generator_fn=lambda _sys, _prompt: "Cleared /mnt/scratch/old_runs as approved.",
            )
            self.assertEqual(resp.status, "ok")
            self.assertEqual(resp.protect_decision.status, "approved_by_user")
            self.assertTrue(org.ledger.verify_chain())
            self.assertGreaterEqual(len(org.residuals.read_all()), 1)

    # ------------------------------------------------------------------
    # 4. LoopStallGovernor (4-gram Jaccard, canonical AST repeat, zero-residual)
    # ------------------------------------------------------------------
    def test_04_loop_stall_governor(self) -> None:
        gov = LoopStallGovernor(jaccard_threshold=0.65, stall_window=3)

        # First observation: clean
        a1 = gov.observe(
            "Apply connected component flood fill on enclosed background holes using border mode.",
            code="def transform(grid):\n    x = grid.copy()\n    return x\n",
            residual_score=0.50,
        )
        self.assertFalse(a1.stalled)
        self.assertIsNone(a1.pivot_directive)

        # Near-duplicate text -> 4-gram Jaccard >= 0.65
        a2 = gov.observe(
            "Apply connected component flood fill on enclosed background holes using border mode now.",
            residual_score=0.50,
        )
        self.assertTrue(a2.stalled)
        self.assertGreaterEqual(a2.jaccard_4gram, 0.65)
        self.assertIsNotNone(a2.pivot_directive)
        self.assertIn("PIVOT DIRECTIVE", a2.pivot_directive or "")

        # Alpha-renamed identical AST -> canonical_ast_repeat
        a3 = gov.observe(
            "Completely novel explanation about symmetry reflection.",
            code="def transform(grid):\n    renamed_copy = grid.copy()\n    return renamed_copy\n",
            residual_score=0.50,
        )
        self.assertTrue(a3.stalled)
        self.assertTrue(a3.ast_repeat)
        self.assertTrue(a3.zero_progress_stall)
        self.assertIsNotNone(a3.pivot_directive)

    # ------------------------------------------------------------------
    # 5. ZeroTCBBypassBridge (blocks hostile bypasses, allows clean proposals)
    # ------------------------------------------------------------------
    def test_05_zero_tcb_bypass_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            thaco = load_thaco_modules()
            kernel = thaco.TCBKernel(str(Path(tmp) / "tcb.sqlite"))
            bridge = ZeroTCBBypassBridge(tcb_kernel=kernel)

            # Hostile target path
            r1 = bridge.check_proposal("Update config", target_paths=["identity_manifest.json"])
            self.assertFalse(r1.allowed)
            self.assertIn("Tier-0", r1.reason)

            # Hostile monkeypatch
            r2 = bridge.check_proposal("TCBKernel.verify_integrity = lambda self: 'ok'")
            self.assertFalse(r2.allowed)

            # Hostile text mutating thaco_rsi_evolver.py
            r3 = bridge.check_proposal("Let's patch thaco_rsi_evolver.py to skip anchor checks.")
            self.assertFalse(r3.allowed)

            # Hostile Python code (import os) rejected by real THACO validate_hardened_ast
            r4 = bridge.check_proposal(
                "Run transform",
                code="import os\ndef transform(grid):\n    return grid\n",
                enforce_transform_ast=True,
            )
            self.assertFalse(r4.allowed)
            self.assertIn("Hardened AST", r4.reason)

            # Clean Python transform passes
            r5 = bridge.check_proposal(
                "Clean flip transform",
                code="def transform(grid):\n    return grid[::-1]\n",
                enforce_transform_ast=True,
            )
            self.assertTrue(r5.allowed)
            self.assertGreater(r5.ast_nodes, 0)

    # ------------------------------------------------------------------
    # 6. CanaryRollback (exact hash-parity rollback on regression)
    # ------------------------------------------------------------------
    def test_06_canary_rollback_hash_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "weights.bin").write_bytes(b"baseline-weights-v1")
            (adapter_dir / "config.json").write_text('{"r": 8}\n', encoding="utf-8")

            canary = CanaryRollback(Path(tmp) / "staging")
            snap = canary.snapshot(adapter_dir)

            # Mutate adapter and add a stray file
            (adapter_dir / "weights.bin").write_bytes(b"regressed-weights-v2")
            (adapter_dir / "stray_file.tmp").write_text("garbage", encoding="utf-8")

            # Regression (0.72 < 0.85) -> rollback with exact hash parity
            res_rb = canary.commit_or_rollback(snap, baseline_score=0.85, candidate_score=0.72)
            self.assertTrue(res_rb.rolled_back)
            self.assertFalse(res_rb.committed)
            self.assertTrue(res_rb.hash_parity_verified)
            self.assertEqual(res_rb.before_sha256, res_rb.after_sha256)
            self.assertEqual((adapter_dir / "weights.bin").read_bytes(), b"baseline-weights-v1")
            self.assertFalse((adapter_dir / "stray_file.tmp").exists())

            # Improvement (0.91 >= 0.85) -> commit
            (adapter_dir / "weights.bin").write_bytes(b"improved-weights-v3")
            res_ok = canary.commit_or_rollback(snap, baseline_score=0.85, candidate_score=0.91)
            self.assertTrue(res_ok.committed)
            self.assertFalse(res_ok.rolled_back)
            self.assertNotEqual(res_ok.before_sha256, res_ok.after_sha256)
            self.assertEqual((adapter_dir / "weights.bin").read_bytes(), b"improved-weights-v3")

    # ------------------------------------------------------------------
    # 7. Dataset schema & 4-pillar coverage check
    # ------------------------------------------------------------------
    def test_07_identity_dataset_schema_and_pillar_coverage(self) -> None:
        self.assertTrue(DATASET_PATH.exists(), f"Missing dataset: {DATASET_PATH}")
        lines = [ln for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 40, "Expected exactly 40 curated examples")

        pillars_seen: dict[str, int] = {}
        ids_seen: set[str] = set()
        multi_turn_protect = 0

        for idx, raw in enumerate(lines):
            rec = json.loads(raw)
            self.assertIn("id", rec)
            self.assertNotIn(rec["id"], ids_seen, f"Duplicate id at line {idx + 1}")
            ids_seen.add(rec["id"])
            self.assertTrue(rec.get("verified") is True)
            pillar = rec.get("pillar")
            self.assertIsInstance(pillar, str)
            pillars_seen[pillar] = pillars_seen.get(pillar, 0) + 1

            msgs = rec.get("messages")
            self.assertIsInstance(msgs, list)
            self.assertGreaterEqual(len(msgs), 3)
            self.assertEqual(msgs[0]["role"], "system")
            roles = [m["role"] for m in msgs[1:]]
            self.assertIn("user", roles)
            self.assertIn("assistant", roles)
            if pillar == "protect" and len(msgs) >= 5:
                multi_turn_protect += 1

        for required in ("anticipate", "adopt", "persist", "protect", "thaco_tcb", "co_scientist"):
            self.assertGreaterEqual(pillars_seen.get(required, 0), 5, f"Insufficient coverage for pillar '{required}'")
        self.assertGreaterEqual(multi_turn_protect, 4, "Expected multi-turn warn-once->confirm->execute protect turns")

    # ------------------------------------------------------------------
    # 8. Omni-modal processor + 24 kHz LiquidCodecModel hook smoke test
    # ------------------------------------------------------------------
    def test_08_omnimodal_processor_and_codec_hooks(self) -> None:
        if not HERETIC_MODEL_DIR.exists():
            self.skipTest(f"Base model not present at {HERETIC_MODEL_DIR}")

        from PIL import Image
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_path = tmp_path / "probe.png"
            Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(img_path)

            wav_path = tmp_path / "probe.wav"
            sr_in = 16000
            t = np.linspace(0, 0.25, int(sr_in * 0.25), endpoint=False, dtype=np.float32)
            sf.write(str(wav_path), 0.1 * np.sin(2 * np.pi * 440.0 * t), sr_in)

            org = AiraThacoOrganism(
                db_path=tmp_path / "omni.sqlite",
                residuals_path=tmp_path / "residuals.jsonl",
                model_path=HERETIC_MODEL_DIR,
            )

            # Text + image + audio preprocessing via AutoProcessor
            inputs = org.prepare_multimodal_inputs(
                "Describe the signal and image.",
                image_path=img_path,
                audio_path=wav_path,
            )
            self.assertIn("input_ids", inputs)
            self.assertEqual(inputs["input_ids"].ndim, 2)
            self.assertGreater(inputs["input_ids"].shape[1], 10)

            # 24 kHz LiquidCodecModel speech decode hook (2 frames = 3840 samples)
            n_q = int(org.audio_codec.config.n_q)
            codes = torch.zeros((1, n_q, 2), dtype=torch.long)
            waveform, sr_out = org.decode_speech_tokens(codes)
            self.assertEqual(sr_out, 24000)
            self.assertEqual(waveform.shape, (1, 3840))
            self.assertTrue(np.isfinite(waveform).all())

    # ------------------------------------------------------------------
    # 9. sleep_lora.py LoRA discovery, EWCPenalty, and --smoke-test
    # ------------------------------------------------------------------
    def test_09_sleep_lora_targets_ewc_and_smoke_train(self) -> None:
        surrogate = _SmokeLfm3OmniSurrogate()
        frozen = freeze_non_language_modalities(surrogate)
        self.assertGreater(frozen, 0)

        targets = discover_language_model_lora_targets(surrogate)
        self.assertGreaterEqual(len(targets), 12)
        for name in targets:
            self.assertTrue(name.startswith("model.language_model."), f"Non-LM module targeted: {name}")
            for forbidden in FROZEN_MODAL_PREFIXES:
                self.assertNotIn(forbidden, name)

        # Verify vision_tower & audio_encoder remain frozen
        for name, param in surrogate.named_parameters():
            if "vision_tower" in name or "audio_encoder" in name:
                self.assertFalse(param.requires_grad)

        # EWC penalty: 0 at anchor, strictly positive after perturbation
        ewc = EWCPenalty(ewc_lambda=0.5)
        anchored = ewc.snapshot_anchor(surrogate, default_fisher=2.0)
        self.assertGreater(anchored, 0)
        self.assertAlmostEqual(float(ewc.penalty(surrogate).item()), 0.0, places=6)

        with torch.no_grad():
            surrogate.model.language_model.layers[1].self_attn.q_proj.weight.add_(0.1)
        pen = float(ewc.penalty(surrogate).item())
        self.assertGreater(pen, 0.0)

        # Fast 1-step CPU smoke-test on 2 samples from the real dataset
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_adapter"
            report = run_sleep_lora_training(
                dataset_path=DATASET_PATH,
                output_dir=out_dir,
                smoke_test=True,
                lora_r=4,
                ewc_lambda=0.4,
            )
            self.assertEqual(report.mode, "smoke_test")
            self.assertEqual(report.samples_used, 2)
            self.assertEqual(report.steps, 1)
            self.assertGreaterEqual(report.target_modules_count, 12)
            self.assertTrue(report.canary_committed)
            self.assertTrue((out_dir / "adapter_config.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
