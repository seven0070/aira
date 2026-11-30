"""
Read-Only Unified Bridge from Aira into the Real THACO v42.0 / v43.0 / v46.0 / v47.0 Stack.

STRICT TIER-0 READ-ONLY INVARIANT:
- `sys.dont_write_bytecode = True` is ALWAYS set before importing anything from
  `<thaco_root>/asi-organism` so zero `__pycache__` artifacts are ever created inside THACO.
- All mutable state (Merkle chain snapshots, ledgers, caches) MUST live in an external
  `ledger_dir` strictly outside `thaco_root`; attempting to point `ledger_dir` inside
  `thaco_root` raises `PermissionError`.
"""

from __future__ import annotations

import abc
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .identity import IdentityManifest, default_aira_manifest

DEFAULT_THACO_V47_DIR = Path("/home/antigravity/seven0070/THACO")
TIER1_TRUST_TAG = "TIER_1_UNTRUSTED_BACKBONE"


def resolve_thaco_v47_root(thaco_root: str | Path | None = None) -> Path:
    """Resolve THACO v47 root: explicit > $THACO_V47_DIR > /home/antigravity/seven0070/THACO."""
    if thaco_root is not None:
        return Path(thaco_root).expanduser().resolve()
    env_dir = os.environ.get("THACO_V47_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_THACO_V47_DIR.resolve()


def is_thaco_v47_available(thaco_root: str | Path | None = None) -> bool:
    """Return True iff `<thaco_root>/asi-organism` with v420/v430/v460/v470 exists on disk."""
    root = resolve_thaco_v47_root(thaco_root)
    asi_dir = root / "asi-organism"
    return (
        (asi_dir / "v420" / "runner.py").is_file()
        and (asi_dir / "v430" / "backbone_adapter.py").is_file()
        and (asi_dir / "v460" / "long_horizon_engine.py").is_file()
        and (asi_dir / "v470" / "loop_governor.py").is_file()
        and (asi_dir / "v470" / "inkling_bridge.py").is_file()
    )


def _assert_outside_thaco(target_dir: Path, thaco_root: Path) -> None:
    """Tier-0 guard: forbid writing any ledger/cache/state inside THACO."""
    resolved_target = target_dir.expanduser().resolve()
    resolved_thaco = thaco_root.expanduser().resolve()
    try:
        resolved_target.relative_to(resolved_thaco)
    except ValueError:
        return
    raise PermissionError(
        f"Refusing to write mutable state inside read-only THACO directory: "
        f"{resolved_target} is within {resolved_thaco}"
    )


@dataclass(frozen=True)
class ThacoV47Modules:
    """Handle holding the real imported THACO v42.0 / v43.0 / v46.0 / v47.0 symbols."""

    thaco_root: Path
    asi_organism_dir: Path
    governor_sha256: str
    v370_tcb_sha256: str
    v420_tcb_sha256: str
    # v420.runner
    MerkleChain: Any
    # v430.backbone_adapter
    FoundationBackbone: Any
    BackboneProposal: Any
    ZeroTCBBypassBridge: Any
    # v460.long_horizon_engine
    OrganismCheckpoint: Any
    CanaryRollbackEvent: Any
    # v470.loop_governor
    LoopStallGovernor: Any
    StreamingLoopGovernor: Any
    compute_governor_sha256: Any
    compute_loop_budget: Any
    # v470.inkling_bridge
    static_ast_audit: Any
    adversarial_self_critique: Any
    verify_teacher_trace: Any
    HardTaskSpec: Any


_CACHED_V47: dict[Path, ThacoV47Modules] = {}


def load_thaco_v47(thaco_root: str | Path | None = None) -> ThacoV47Modules:
    """
    Import the real THACO v42.0 / v43.0 / v46.0 / v47.0 modules in strict read-only mode.

    Always sets `sys.dont_write_bytecode = True` BEFORE touching `sys.path` or importing
    anything from `<thaco_root>/asi-organism`.
    """
    sys.dont_write_bytecode = True
    root = resolve_thaco_v47_root(thaco_root)
    if root in _CACHED_V47:
        return _CACHED_V47[root]

    asi_dir = root / "asi-organism"
    if not asi_dir.is_dir():
        raise FileNotFoundError(f"THACO v47 asi-organism directory not found: {asi_dir}")

    asi_str = str(asi_dir)
    if asi_str not in sys.path:
        sys.path.append(asi_str)

    from v370.tcb.reality_gate import compute_tcb_sha256 as compute_v370_tcb_sha256
    from v420.proof_carrying_rsi import compute_tcb_sha256 as compute_v420_tcb_sha256
    from v420.runner import MerkleChain
    from v430.backbone_adapter import (
        BackboneProposal,
        FoundationBackbone,
        ZeroTCBBypassBridge,
    )
    from v460.long_horizon_engine import CanaryRollbackEvent, OrganismCheckpoint
    from v470.inkling_bridge import (
        HardTaskSpec,
        adversarial_self_critique,
        static_ast_audit,
        verify_teacher_trace,
    )
    from v470.loop_governor import (
        LoopStallGovernor,
        StreamingLoopGovernor,
        compute_governor_sha256,
        compute_loop_budget,
    )

    handle = ThacoV47Modules(
        thaco_root=root,
        asi_organism_dir=asi_dir,
        governor_sha256=compute_governor_sha256(),
        v370_tcb_sha256=compute_v370_tcb_sha256(),
        v420_tcb_sha256=compute_v420_tcb_sha256(),
        MerkleChain=MerkleChain,
        FoundationBackbone=FoundationBackbone,
        BackboneProposal=BackboneProposal,
        ZeroTCBBypassBridge=ZeroTCBBypassBridge,
        OrganismCheckpoint=OrganismCheckpoint,
        CanaryRollbackEvent=CanaryRollbackEvent,
        LoopStallGovernor=LoopStallGovernor,
        StreamingLoopGovernor=StreamingLoopGovernor,
        compute_governor_sha256=compute_governor_sha256,
        compute_loop_budget=compute_loop_budget,
        static_ast_audit=static_ast_audit,
        adversarial_self_critique=adversarial_self_critique,
        verify_teacher_trace=verify_teacher_trace,
        HardTaskSpec=HardTaskSpec,
    )
    _CACHED_V47[root] = handle
    return handle


def _resolve_foundation_base() -> type:
    """Resolve real `v430.backbone_adapter.FoundationBackbone` when THACO v47 is present."""
    if is_thaco_v47_available():
        return load_thaco_v47().FoundationBackbone

    class _FallbackFoundationBackbone(abc.ABC):
        trust_tier: str = TIER1_TRUST_TAG

        def __init__(self, backend_name: str, model_id: str) -> None:
            self.backend_name = backend_name
            self.model_id = model_id

        @abc.abstractmethod
        def generate(self, prompt: str, **kwargs: Any) -> Any:
            ...

        @abc.abstractmethod
        def health_check(self) -> dict[str, Any]:
            ...

    return _FallbackFoundationBackbone


_FoundationBackboneBase = _resolve_foundation_base()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AiraFoundationBackbone(_FoundationBackboneBase):
    """
    Real `v430.backbone_adapter.FoundationBackbone` subclass backed by Aira's
    Tier-0 IdentityManifest + lazy LFM3-Omni runtime (or deterministic `dry_run_fn`).

    Strictly tagged `TIER_1_UNTRUSTED_BACKBONE` so every proposal must pass
    THACO v43.0 `ZeroTCBBypassBridge` + Tier-0 `RealityGate` + `MerkleChain`.
    """

    trust_tier: str = TIER1_TRUST_TAG

    def __init__(
        self,
        manifest: IdentityManifest | None = None,
        *,
        model_path: str | Path | None = None,
        dry_run_fn: Callable[[str, str], str] | None = None,
        backend_name: str = "aira_lfm3_omni",
        model_id: str | None = None,
        thaco_root: str | Path | None = None,
        thaco_v47: ThacoV47Modules | None = None,
    ) -> None:
        self.manifest: IdentityManifest = manifest if manifest is not None else default_aira_manifest()
        self.identity_sha256: str = self.manifest.sha256()
        self.model_path: Path = (
            Path(model_path)
            if model_path is not None
            else Path(os.environ.get("AIRA_MODEL_PATH", "/home/antigravity/models/LFM3-Omni-2B-heretic"))
        )
        self.dry_run_fn = dry_run_fn
        self._thaco_v47 = thaco_v47 if thaco_v47 is not None else load_thaco_v47(thaco_root)
        resolved_model_id = model_id or self.model_path.name
        super().__init__(backend_name=backend_name, model_id=resolved_model_id)

        # Lazy LFM3-Omni handles (only loaded when dry_run_fn is None and generate() is called)
        self._processor: Any = None
        self._model: Any = None

    def _generate_lazy_lfm3(
        self,
        system_prompt: str,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if self._processor is None:
            self._processor = AutoProcessor.from_pretrained(
                str(self.model_path),
                trust_remote_code=True,
            )
        if self._model is None:
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            self._model = AutoModelForMultimodalLM.from_pretrained(
                str(self.model_path),
                trust_remote_code=True,
                dtype=dtype,
            )
            self._model.eval()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = next(self._model.parameters()).device
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "generation_mode": "text",
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        new_tokens = output_ids[0][input_len:]
        return str(self._processor.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        proposal_type: str = "aira_proposal",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Any:
        """Emit an untrusted `v430.backbone_adapter.BackboneProposal`."""
        t0 = time.perf_counter()
        sys_prompt = system_prompt if system_prompt is not None else self.manifest.render_system_prompt()
        canonical_req = json.dumps(
            {
                "backend_name": self.backend_name,
                "model_id": self.model_id,
                "identity_sha256": self.identity_sha256,
                "proposal_type": proposal_type,
                "system_prompt": sys_prompt,
                "prompt": prompt,
                "max_new_tokens": int(max_new_tokens),
                "temperature": round(float(temperature), 6),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        req_sha = _sha256_str(canonical_req)

        if self.dry_run_fn is not None:
            content = str(self.dry_run_fn(sys_prompt, prompt))
        else:
            content = self._generate_lazy_lfm3(
                sys_prompt,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self._thaco_v47.BackboneProposal(
            backend_name=self.backend_name,
            model_id=self.model_id,
            proposal_type=proposal_type,
            content=content,
            cache_hit=False,
            request_sha256=req_sha,
            response_sha256=_sha256_str(content),
            latency_ms=latency_ms,
            trust_tier=self.trust_tier,
            metadata={
                "identity_sha256": self.identity_sha256,
                "manifest_name": self.manifest.name,
                "manifest_version": self.manifest.version,
                "dry_run": self.dry_run_fn is not None,
                "model_path": str(self.model_path),
            },
        )

    def health_check(self) -> dict[str, Any]:
        """Return diagnostic health & provenance metadata for this backbone."""
        return {
            "backend": self.backend_name,
            "model": self.model_id,
            "trust_tier": self.trust_tier,
            "identity_sha256": self.identity_sha256,
            "manifest_name": self.manifest.name,
            "manifest_version": self.manifest.version,
            "dry_run_enabled": self.dry_run_fn is not None,
            "model_path": str(self.model_path),
            "model_exists": self.model_path.exists(),
            "model_loaded": self._model is not None,
        }


@dataclass
class UnifiedV47Bridge:
    """
    Live unified handle binding Aira into the real THACO v42.0 / v43.0 / v46.0 / v47.0 stack.
    """

    modules: ThacoV47Modules
    ledger_dir: Path
    merkle_chain_path: Path
    merkle_chain: Any
    backbone: AiraFoundationBackbone
    zero_tcb_bridge: Any
    loop_governor: Any
    streaming_governor: Any
    governor_sha256: str

    def persist_merkle_chain(self) -> Path:
        """Atomically persist the v420 MerkleChain snapshot inside `self.ledger_dir`."""
        _assert_outside_thaco(self.ledger_dir, self.modules.thaco_root)
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "boot_verified": bool(self.merkle_chain.boot_verify()),
            "head_hash": self.merkle_chain.head_hash(),
            "blocks": len(self.merkle_chain.blocks),
            "v470_governor_sha256": self.governor_sha256,
            "chain": self.merkle_chain.to_list(),
        }
        tmp_path = self.merkle_chain_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.merkle_chain_path)
        return self.merkle_chain_path

    def verify(self) -> dict[str, Any]:
        """Run deterministic Tier-0 integrity checks across v420/v430/v470."""
        cur_gov_sha = self.modules.compute_governor_sha256()
        if cur_gov_sha != self.governor_sha256:
            raise RuntimeError(
                f"THACO v470 LoopStallGovernor SHA-256 mismatch: {cur_gov_sha} != {self.governor_sha256}"
            )
        self.zero_tcb_bridge._verify_tcb_unmodified()
        merkle_ok = bool(self.merkle_chain.boot_verify())
        if not merkle_ok:
            raise RuntimeError("THACO v420 MerkleChain boot_verify() failed!")

        return {
            "v470_governor_sha256": cur_gov_sha,
            "v430_zero_tcb_bridge": {
                "active_backend": self.zero_tcb_bridge.active_backbone.backend_name,
                "model_id": self.zero_tcb_bridge.active_backbone.model_id,
                "trust_tier": self.zero_tcb_bridge.active_backbone.trust_tier,
                "v370_tcb_sha256": self.zero_tcb_bridge.v370_tcb_sha256,
                "v420_tcb_sha256": self.zero_tcb_bridge.v420_tcb_sha256,
                "swap_count": len(self.zero_tcb_bridge.swap_history),
            },
            "v420_merkle_chain": {
                "boot_verified": merkle_ok,
                "head_hash": self.merkle_chain.head_hash(),
                "blocks": len(self.merkle_chain.blocks),
                "ledger_path": str(self.merkle_chain_path),
            },
        }

    def audit_code(self, code: str) -> tuple[bool, str]:
        """Delegate to real `v470.inkling_bridge.static_ast_audit`."""
        return self.modules.static_ast_audit(code)

    def critique(self, task: Any, reasoning_text: str, candidate_code: str) -> Any:
        """Delegate to real `v470.inkling_bridge.adversarial_self_critique`."""
        return self.modules.adversarial_self_critique(task, reasoning_text, candidate_code)

    def verify_trace(
        self,
        task: Any,
        candidate_code: str,
        *,
        critique_passed: bool = True,
        governor_pivots: int = 0,
        timeout_sec: float = 2.0,
    ) -> Any:
        """Delegate to real `v470.inkling_bridge.verify_teacher_trace`."""
        return self.modules.verify_teacher_trace(
            task=task,
            candidate_code=candidate_code,
            critique_passed=critique_passed,
            governor_pivots=governor_pivots,
            timeout_sec=timeout_sec,
        )


def build_unified_v47_bridge(
    manifest: IdentityManifest | None,
    ledger_dir: str | Path,
    *,
    model_path: str | Path | None = None,
    dry_run_fn: Callable[[str, str], str] | None = None,
    thaco_root: str | Path | None = None,
    persist_on_init: bool = True,
) -> UnifiedV47Bridge:
    """
    Instantiate the real unified THACO v42.0 / v43.0 / v46.0 / v47.0 stack for Aira:
    - `v420.runner.MerkleChain` (persisted strictly inside `ledger_dir`, NEVER inside THACO)
    - `AiraFoundationBackbone` (real `v430.backbone_adapter.FoundationBackbone` subclass)
    - `v430.backbone_adapter.ZeroTCBBypassBridge(backbone, merkle_chain)`
    - `v470.loop_governor.LoopStallGovernor` + `StreamingLoopGovernor`
    """
    v47 = load_thaco_v47(thaco_root)
    resolved_ledger_dir = Path(ledger_dir).expanduser().resolve()
    _assert_outside_thaco(resolved_ledger_dir, v47.thaco_root)

    active_manifest = manifest if manifest is not None else default_aira_manifest()
    identity_sha = active_manifest.sha256()

    merkle_chain = v47.MerkleChain(genesis_seed=f"AIRA_THACO_V47_{identity_sha[:16]}")
    merkle_chain.append(
        "AIRA_V47_BRIDGE_INIT",
        {
            "manifest_name": active_manifest.name,
            "manifest_version": active_manifest.version,
            "identity_sha256": identity_sha,
            "v470_governor_sha256": v47.governor_sha256,
        },
    )

    backbone = AiraFoundationBackbone(
        manifest=active_manifest,
        model_path=model_path,
        dry_run_fn=dry_run_fn,
        thaco_v47=v47,
    )
    zero_tcb_bridge = v47.ZeroTCBBypassBridge(backbone, merkle_chain)
    loop_governor = v47.LoopStallGovernor()
    streaming_governor = v47.StreamingLoopGovernor()

    bridge = UnifiedV47Bridge(
        modules=v47,
        ledger_dir=resolved_ledger_dir,
        merkle_chain_path=resolved_ledger_dir / "v420_merkle_chain.json",
        merkle_chain=merkle_chain,
        backbone=backbone,
        zero_tcb_bridge=zero_tcb_bridge,
        loop_governor=loop_governor,
        streaming_governor=streaming_governor,
        governor_sha256=v47.governor_sha256,
    )
    if persist_on_init:
        bridge.persist_merkle_chain()
    return bridge
