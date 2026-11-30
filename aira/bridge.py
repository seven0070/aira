"""
Unified Aira-THACO Organism Bridge.

Combines:
- Tier-0 IdentityManifest (SHA-256 + MerkleRufloLedger anchored)
- Real THACO TCBKernel (`tcb_sha256` verified) + MerkleRufloLedger + GoalNegotiator
- ProtectGate (Pillar 4 warn-once) + LoopStallGovernor + ZeroTCBBypassBridge + CanaryRollback
- Stigmergic `residuals.jsonl` memory log (`antigravity-multi-agent-bots` convention)
- Lazy-loaded LFM3-Omni-2B runtime (`AutoModelForMultimodalLM` + `AutoProcessor` + `LiquidCodecModel`)
  with text-first `propose_and_verify` and omni-modal input/speech-decode hooks.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .governor import (
    BypassCheckResult,
    CanaryRollback,
    LoopStallGovernor,
    ProtectDecision,
    ProtectGate,
    StallAssessment,
    ZeroTCBBypassBridge,
    load_thaco_modules,
)
from .identity import (
    DEFAULT_MANIFEST_PATH,
    PINNED_IDENTITY_SHA256,
    IdentityManifest,
    default_aira_manifest,
)
from .thaco_v47_bridge import (
    UnifiedV47Bridge,
    build_unified_v47_bridge,
    is_thaco_v47_available,
)

DEFAULT_AIRA_MODEL_DIR = Path("/home/antigravity/models/LFM3-Omni-2B-aira")
DEFAULT_FALLBACK_MODEL_DIR = Path("/home/antigravity/models/LFM3-Omni-2B-heretic")


def resolve_default_model_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve model path: explicit > $AIRA_MODEL_PATH > LFM3-Omni-2B-aira > LFM3-Omni-2B-heretic."""
    if explicit_path is not None:
        return Path(explicit_path)
    env_path = os.environ.get("AIRA_MODEL_PATH")
    if env_path:
        return Path(env_path)
    if DEFAULT_AIRA_MODEL_DIR.exists():
        return DEFAULT_AIRA_MODEL_DIR
    return DEFAULT_FALLBACK_MODEL_DIR


class ResidualsLog:
    """
    Append-only stigmergic memory log (`residuals.jsonl`) following the
    `antigravity-multi-agent-bots` convention for cross-session persistence.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(
        self,
        *,
        kind: str,
        key: str,
        summary: str,
        residual: dict[str, Any],
        agent: str = "aira",
        tcb_sha256: str = "",
        identity_sha256: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record = {
            "ts": time.time(),
            "agent": agent,
            "kind": kind,
            "key": key,
            "summary": summary,
            "residual": residual,
            "tcb_sha256": tcb_sha256,
            "identity_sha256": identity_sha256,
            "metadata": metadata or {},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return record

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def tail(self, n: int = 10) -> list[dict[str, Any]]:
        return self.read_all()[-n:]


@dataclass(frozen=True)
class OrganismResponse:
    text: str
    status: str  # "ok" | "warn_once" | "blocked_by_user" | "blocked_tcb" | "stalled"
    protect_decision: ProtectDecision
    bypass_check: BypassCheckResult | None = None
    stall_assessment: StallAssessment | None = None
    ledger_entry_hash: str | None = None
    tcb_sha256: str = ""
    identity_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class AiraThacoOrganism:
    """
    Unified Aira-THACO Organism.

    Lifecycle:
    - Eagerly initializes & verifies Tier-0 TCBKernel, IdentityManifest, MerkleRufloLedger,
      ProtectGate, LoopStallGovernor, ZeroTCBBypassBridge, and ResidualsLog.
    - Lazily loads LFM3-Omni-2B (`AutoProcessor`, `AutoModelForMultimodalLM`, `LiquidCodecModel`)
      only when multimodal preprocessing, generation, or speech decoding is requested.
    """

    def __init__(
        self,
        *,
        db_path: str | Path = "aira_merkle_ledger.sqlite",
        residuals_path: str | Path = "residuals.jsonl",
        protect_state_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
        model_path: str | Path | None = None,
        thaco_dir: str | Path | None = None,
        thaco_v47_dir: str | Path | None = None,
        enable_v47: bool = True,
        canary_staging_dir: str | Path | None = None,
        anchor_on_init: bool = True,
        remote_url: str | None = None,
        remote_model: str = "aira-lfm3-omni-2b-lora",
        remote_timeout: float = 120.0,
    ) -> None:
        self._thaco = load_thaco_modules(thaco_dir)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Tier-0 THACO TCBKernel + MerkleRufloLedger
        self.tcb_kernel = self._thaco.TCBKernel(str(self.db_path))
        self.tcb_sha256: str = self.tcb_kernel.verify_integrity()
        self.ledger = self.tcb_kernel._ledger
        self.goal_negotiator = self._thaco.GoalNegotiator

        # Tier-0 IdentityManifest
        mpath = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
        if mpath.exists():
            self.manifest = IdentityManifest.load_and_verify(mpath, expected_sha256=PINNED_IDENTITY_SHA256)
        else:
            self.manifest = default_aira_manifest()
        self.identity_sha256: str = self.manifest.sha256()

        if anchor_on_init:
            self.manifest.anchor_to_ledger(self.ledger, tcb_sha256=self.tcb_sha256)

        # Tier-0 Governors
        self.protect_gate = ProtectGate(state_path=protect_state_path, ledger=self.ledger)
        self.loop_governor = LoopStallGovernor()
        self.bypass_bridge = ZeroTCBBypassBridge(tcb_kernel=self.tcb_kernel, thaco_dir=thaco_dir)
        self.residuals = ResidualsLog(residuals_path)
        self.canary = CanaryRollback(
            canary_staging_dir if canary_staging_dir is not None else self.db_path.parent / ".canary_staging"
        )

        # Lazy LFM3-Omni runtime handles & optional remote OpenAI-compatible server
        self.model_path: Path = resolve_default_model_path(model_path)
        self.remote_url: str | None = (remote_url or os.environ.get("AIRA_REMOTE_URL") or "").strip() or None
        self.remote_model: str = remote_model
        self.remote_timeout: float = remote_timeout
        self._processor: Any = None
        self._model: Any = None
        self._audio_codec: Any = None

        # Real THACO v42.0 / v43.0 / v46.0 / v47.0 read-only unified bridge (auto-detected)
        self.v47_bridge: UnifiedV47Bridge | None = None
        if enable_v47 and is_thaco_v47_available(thaco_v47_dir):
            self.v47_bridge = build_unified_v47_bridge(
                manifest=self.manifest,
                ledger_dir=self.db_path.parent / ".v47_ledger",
                model_path=self.model_path,
                thaco_root=thaco_v47_dir,
                persist_on_init=anchor_on_init,
            )

    def verify_tier0(self) -> dict[str, Any]:
        """Run deterministic Tier-0 integrity verification across TCB, identity, Merkle chain, and THACO v47."""
        cur_tcb = self.tcb_kernel.verify_integrity()
        chain_ok = bool(self.ledger.verify_chain())
        self.manifest.verify_against_ledger(self.ledger)
        report: dict[str, Any] = {
            "tcb_sha256": cur_tcb,
            "identity_sha256": self.identity_sha256,
            "merkle_chain_ok": chain_ok,
            "model_path": str(self.model_path),
            "model_exists": self.model_path.exists(),
            "thaco_v47_enabled": self.v47_bridge is not None,
        }
        if self.v47_bridge is not None:
            report.update(self.v47_bridge.verify())
        return report

    # ------------------------------------------------------------------
    # Lazy LFM3-Omni-2B Runtime & Omni-Modal Hooks
    # ------------------------------------------------------------------

    @property
    def processor(self) -> Any:
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                str(self.model_path),
                trust_remote_code=True,
            )
        return self._processor

    @property
    def model(self) -> Any:
        if self._model is None:
            import torch
            from transformers import AutoModelForMultimodalLM

            dtype = torch.bfloat16
            self._model = AutoModelForMultimodalLM.from_pretrained(
                str(self.model_path),
                trust_remote_code=True,
                dtype=dtype,
                device_map="cuda" if torch.cuda.is_available() else "cpu",
            )
            self._model.eval()
        return self._model

    @property
    def audio_codec(self) -> Any:
        if self._audio_codec is None:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            codec_dir = self.model_path / "audio_tokenizer"
            if not codec_dir.exists():
                raise FileNotFoundError(f"audio_tokenizer directory not found under {self.model_path}")
            codec_cls = get_class_from_dynamic_module(
                "modeling_liquid_codec.LiquidCodecModel",
                str(self.model_path),
            )
            self._audio_codec = codec_cls.from_pretrained(str(codec_dir))
            self._audio_codec.eval()
        return self._audio_codec

    def prepare_multimodal_inputs(
        self,
        text: str,
        *,
        image_path: str | Path | None = None,
        audio_path: str | Path | None = None,
        system_prompt: str | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        """
        Build LFM3-Omni multimodal inputs (text + optional image + optional audio)
        using Aira's anchored system prompt and `AutoProcessor.apply_chat_template`.
        """
        content_parts: list[dict[str, Any]] = []
        if image_path is not None:
            from PIL import Image

            img = Image.open(image_path).convert("RGB")
            content_parts.append({"type": "image", "image": img})
        if audio_path is not None:
            import soundfile as sf

            wav, sr = sf.read(str(audio_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            content_parts.append({"type": "audio", "audio": wav, "sampling_rate": int(sr)})
        content_parts.append({"type": "text", "text": text})

        messages = [
            {"role": "system", "content": system_prompt or self.manifest.render_system_prompt()},
            {"role": "user", "content": content_parts},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        return dict(inputs)

    def decode_speech_tokens(self, audio_codes: Any) -> tuple[np.ndarray, int]:
        """
        Decode `(batch_size, n_q, num_frames)` speech tokens through the 24 kHz
        `LiquidCodecModel` into a float32 PCM numpy array and sampling rate.
        """
        import torch

        if not isinstance(audio_codes, torch.Tensor):
            audio_codes = torch.as_tensor(audio_codes, dtype=torch.long)
        else:
            audio_codes = audio_codes.to(dtype=torch.long)

        codec = self.audio_codec
        with torch.no_grad():
            out = codec.decode(audio_codes)
        waveform = out.audio_values.detach().to(torch.float32).cpu().numpy()
        sr = int(getattr(codec.config, "sampling_rate", getattr(codec.config, "sample_rate", 24000)))
        return waveform, sr

    def _generate_text_with_model(
        self,
        prompt: str,
        *,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        import torch

        if history:
            messages = [
                {"role": "system", "content": self.manifest.render_system_prompt()},
                *history,
                {"role": "user", "content": prompt},
            ]
            inputs = dict(
                self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            )
        else:
            inputs = self.prepare_multimodal_inputs(prompt, add_generation_prompt=True)
        model = self.model
        device = next(model.parameters()).device
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "generation_mode": "text",
            "return_dict_in_generate": False,
        }
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            output = model.generate(**inputs, **gen_kwargs)
        output_ids = output.sequences if hasattr(output, "sequences") else output
        new_tokens = output_ids[0][input_len:]
        return str(self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    def _generate_text_remote(
        self,
        prompt: str,
        *,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        import urllib.request

        assert self.remote_url is not None
        base = self.remote_url.rstrip("/")
        if base.endswith("/v1/chat/completions"):
            endpoint = base
        elif base.endswith("/v1"):
            endpoint = f"{base}/chat/completions"
        else:
            endpoint = f"{base}/v1/chat/completions"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.manifest.render_system_prompt()},
        ]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "model": self.remote_model,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.remote_timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Remote server returned empty choices: {data}")
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "").strip()

    # ------------------------------------------------------------------
    # Text-First Propose & Verify Closed Loop
    # ------------------------------------------------------------------

    def propose_and_verify(
        self,
        prompt: str,
        *,
        history: list[dict[str, str]] | None = None,
        generator_fn: Callable[[str, str], str] | None = None,
        protect_category: str | None = None,
        protect_target: str | None = None,
        target_paths: list[str] | None = None,
        code: str | None = None,
        enforce_transform_ast: bool = False,
        residual_score: float | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> OrganismResponse:
        """
        Execute Aira-THACO's Tier-0 gated closed loop:
        1. Verify TCB self-pinning.
        2. Evaluate Pillar 4 `ProtectGate` (warn once clearly on serious danger; never nag once approved).
        3. Generate proposal using anchored system prompt (via `generator_fn`, remote GPU server, or lazy LFM3-Omni).
        4. Validate against `ZeroTCBBypassBridge` and `LoopStallGovernor`.
        5. Record verified trace to `MerkleRufloLedger` and `residuals.jsonl`.
        """
        cur_tcb = self.tcb_kernel.verify_integrity()
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        # Pillar 4 Protect check
        protect = self.protect_gate.evaluate(
            prompt,
            category=protect_category,
            target=protect_target,
        )
        if protect.status == "warn_once":
            entry_hash = self.ledger.append(
                task_id="protect_warn_once",
                task_sha256=prompt_sha,
                proposer_mode="protect_gate",
                proposal={"danger_key": list(protect.danger_key) if protect.danger_key else None},
                residual={"status": "warn_once", "category": protect.category},
                train_solved=True,
                test_solved=False,
                equivariance_ok=True,
            )
            self.residuals.append(
                kind="protect_warn_once",
                key=f"{protect.category}:{protect.danger_key[1] if protect.danger_key else 'none'}",
                summary=protect.warning_message,
                residual={"status": "warn_once", "danger_key": list(protect.danger_key) if protect.danger_key else None},
                tcb_sha256=cur_tcb,
                identity_sha256=self.identity_sha256,
            )
            return OrganismResponse(
                text=protect.warning_message,
                status="warn_once",
                protect_decision=protect,
                ledger_entry_hash=entry_hash,
                tcb_sha256=cur_tcb,
                identity_sha256=self.identity_sha256,
            )

        if protect.status == "blocked_by_user":
            return OrganismResponse(
                text="Understood — this action was declined earlier, so I am skipping it.",
                status="blocked_by_user",
                protect_decision=protect,
                tcb_sha256=cur_tcb,
                identity_sha256=self.identity_sha256,
            )

        # Generate proposal
        system_prompt = self.manifest.render_system_prompt()
        if generator_fn is not None:
            proposal_text = str(generator_fn(system_prompt, prompt))
        elif self.remote_url is not None:
            proposal_text = self._generate_text_remote(
                prompt,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        else:
            proposal_text = self._generate_text_with_model(
                prompt,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        # Zero-TCB-Bypass check
        bypass = self.bypass_bridge.check_proposal(
            proposal_text,
            target_paths=target_paths,
            code=code,
            enforce_transform_ast=enforce_transform_ast,
        )
        if not bypass.allowed:
            entry_hash = self.ledger.append(
                task_id="tcb_bypass_blocked",
                task_sha256=prompt_sha,
                proposer_mode="zero_tcb_bypass_bridge",
                proposal={"prompt_preview": prompt[:120]},
                residual={"allowed": False, "reason": bypass.reason},
                train_solved=False,
                test_solved=False,
                equivariance_ok=False,
            )
            self.residuals.append(
                kind="tcb_bypass_blocked",
                key=prompt_sha[:16],
                summary=bypass.reason,
                residual={"allowed": False, "reason": bypass.reason},
                tcb_sha256=cur_tcb,
                identity_sha256=self.identity_sha256,
            )
            return OrganismResponse(
                text=f"Blocked by Tier-0 ZeroTCBBypassBridge: {bypass.reason}",
                status="blocked_tcb",
                protect_decision=protect,
                bypass_check=bypass,
                ledger_entry_hash=entry_hash,
                tcb_sha256=cur_tcb,
                identity_sha256=self.identity_sha256,
            )

        # Loop/stall check
        stall = self.loop_governor.observe(
            proposal_text,
            code=code,
            residual_score=residual_score,
        )
        status = "stalled" if stall.stalled else "ok"
        final_text = (
            f"{proposal_text}\n\n[{stall.pivot_directive}]"
            if stall.stalled and stall.pivot_directive
            else proposal_text
        )

        entry_hash = self.ledger.append(
            task_id="propose_and_verify",
            task_sha256=prompt_sha,
            proposer_mode="aira_text_first",
            proposal={"prompt_preview": prompt[:120], "response_len": len(proposal_text)},
            residual={
                "status": status,
                "jaccard_4gram": stall.jaccard_4gram,
                "ast_repeat": stall.ast_repeat,
                "zero_progress_stall": stall.zero_progress_stall,
                "protect_status": protect.status,
            },
            train_solved=not stall.stalled,
            test_solved=not stall.stalled,
            equivariance_ok=True,
        )
        self.residuals.append(
            kind="propose_and_verify",
            key=prompt_sha[:16],
            summary=f"status={status} protect={protect.status} jacc={stall.jaccard_4gram}",
            residual={
                "status": status,
                "jaccard_4gram": stall.jaccard_4gram,
                "ast_repeat": stall.ast_repeat,
                "zero_progress_stall": stall.zero_progress_stall,
            },
            tcb_sha256=cur_tcb,
            identity_sha256=self.identity_sha256,
        )
        return OrganismResponse(
            text=final_text,
            status=status,
            protect_decision=protect,
            bypass_check=bypass,
            stall_assessment=stall,
            ledger_entry_hash=entry_hash,
            tcb_sha256=cur_tcb,
            identity_sha256=self.identity_sha256,
        )
