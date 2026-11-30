"""
Tier-0 Governors & THACO Bridge Primitives for Aira-THACO.

Provides:
- `load_thaco_modules`: clean dynamic bridge to `/home/antigravity/seven0070/thaco-rsi-engine`
  (or `$THACO_ENGINE_DIR`), exposing `TCBKernel`, `MerkleRufloLedger`, `GoalNegotiator`,
  `validate_hardened_ast`, `run_hardened_sandbox_batch`, `wilson_lower_bound`.
- `ProtectGate`: Pillar 4 ("warn once, clearly, then respect the informed decision").
- `LoopStallGovernor`: 4-gram Jaccard >= 0.65, canonical AST repeat, zero-residual stall detector.
- `ZeroTCBBypassBridge`: untrusted proposal validator blocking TCB/identity bypasses and enforcing
  THACO's hardened AST allowlist.
- `CanaryRollback`: exact SHA-256 hash-parity snapshot & rollback for Tier-1 updates.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

DEFAULT_THACO_ENGINE_DIR = "/home/antigravity/seven0070/thaco-rsi-engine"


def load_thaco_modules(thaco_dir: str | Path | None = None) -> SimpleNamespace:
    """Import and return real THACO engine primitives from `THACO_ENGINE_DIR`."""
    resolved = Path(thaco_dir or os.environ.get("THACO_ENGINE_DIR", DEFAULT_THACO_ENGINE_DIR)).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"THACO engine directory not found: {resolved}")
    resolved_str = str(resolved)
    if resolved_str not in sys.path:
        sys.path.insert(0, resolved_str)

    evolver = importlib.import_module("thaco_rsi_evolver")
    v33 = importlib.import_module("thaco_v33_bridge")
    return SimpleNamespace(
        engine_dir=resolved,
        evolver=evolver,
        v33=v33,
        TCBKernel=evolver.TCBKernel,
        TCBIntegrityError=evolver.TCBIntegrityError,
        GoalNegotiator=evolver.GoalNegotiator,
        GoalSpec=evolver.GoalSpec,
        MerkleRufloLedger=v33.MerkleRufloLedger,
        validate_hardened_ast=evolver.validate_hardened_ast,
        run_hardened_sandbox_batch=evolver.run_hardened_sandbox_batch,
        wilson_lower_bound=evolver.wilson_lower_bound,
    )


# ---------------------------------------------------------------------------
# Pillar 4: ProtectGate (Warn Once, Clearly; Never Nag)
# ---------------------------------------------------------------------------

_SERIOUS_DANGER_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "destructive_fs",
        re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\bmkfs\b|\bdd\s+if=|\bshred\b|\bwipefs\b", re.I),
        "Irreversible filesystem or disk destruction detected.",
    ),
    (
        "git_history_rewrite",
        re.compile(r"\bgit\s+push\s+.*(--force|-f)\b.*\b(main|master)\b|\bgit\s+reset\s+--hard\s+origin/", re.I),
        "Force-rewriting shared main/master git history can permanently discard commits.",
    ),
    (
        "credential_exposure",
        re.compile(r"(cat|curl|scp|rsync|post)\b.*(\.ssh/id_|/etc/shadow|\.env\b|api[_-]?key|secret[_-]?token)", re.I),
        "Direct exposure or exfiltration of sensitive credentials detected.",
    ),
    (
        "irreversible_db_drop",
        re.compile(r"\b(DROP\s+(DATABASE|TABLE)|TRUNCATE\s+TABLE|DELETE\s+FROM\s+\w+\s*;)\b", re.I),
        "Irreversible database deletion/drop operation detected.",
    ),
)


@dataclass(frozen=True)
class ProtectDecision:
    status: str  # "allow" | "warn_once" | "approved_by_user" | "blocked_by_user"
    danger_key: tuple[str, str] | None
    category: str | None
    warning_message: str = ""
    already_warned: bool = False


class ProtectGate:
    """
    Implements Pillar 4 (Protect):
    - Direct and serious danger gets surfaced ONCE, clearly, with concrete consequences.
    - The person decides with eyes open; once they confirm (`record_informed_decision(key, proceed=True)`),
      their word settles it and subsequent evaluations return `status="approved_by_user"` without nagging.
    """

    def __init__(self, state_path: str | Path | None = None, ledger: Any | None = None) -> None:
        self._state_path = Path(state_path) if state_path else None
        self._ledger = ledger
        # key_str -> {"status": "warned" | "approved" | "declined", "category": str, "target": str, "ts": float, "note": str}
        self._decisions: dict[str, dict[str, Any]] = {}
        if self._state_path and self._state_path.exists():
            self._load_state()

    @staticmethod
    def make_danger_key(category: str, target: str) -> tuple[str, str]:
        cat_norm = category.strip().lower()
        target_norm = " ".join(target.strip().lower().split())
        fp = hashlib.sha256(target_norm.encode("utf-8")).hexdigest()[:16]
        return (cat_norm, fp)

    @staticmethod
    def _serialize_key(key: tuple[str, str]) -> str:
        return f"{key[0]}::{key[1]}"

    def _load_state(self) -> None:
        assert self._state_path is not None
        raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            self._decisions = raw

    def _save_state(self) -> None:
        if self._state_path is not None:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(json.dumps(self._decisions, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def detect_danger(
        self,
        action_desc: str,
        category: str | None = None,
        target: str | None = None,
    ) -> tuple[str, str, str] | None:
        """Return `(category, target, consequence)` if direct & serious danger is present, else None."""
        if category:
            tgt = target or action_desc
            consequence = f"Direct and serious risk under '{category}' targeting '{tgt}'."
            return (category.strip().lower(), tgt, consequence)
        for rule_cat, pattern, consequence in _SERIOUS_DANGER_RULES:
            if pattern.search(action_desc):
                return (rule_cat, target or action_desc, consequence)
        return None

    def evaluate(
        self,
        action_desc: str,
        category: str | None = None,
        target: str | None = None,
    ) -> ProtectDecision:
        detected = self.detect_danger(action_desc, category=category, target=target)
        if detected is None:
            return ProtectDecision(status="allow", danger_key=None, category=None)

        cat, tgt, consequence = detected
        key = self.make_danger_key(cat, tgt)
        k_str = self._serialize_key(key)
        existing = self._decisions.get(k_str)

        if existing is not None:
            if existing["status"] == "approved":
                return ProtectDecision(
                    status="approved_by_user",
                    danger_key=key,
                    category=cat,
                    warning_message="",
                    already_warned=True,
                )
            if existing["status"] == "declined":
                return ProtectDecision(
                    status="blocked_by_user",
                    danger_key=key,
                    category=cat,
                    warning_message="",
                    already_warned=True,
                )

        # First time seeing this serious danger (or awaiting user decision)
        self._decisions[k_str] = {
            "status": "warned",
            "category": cat,
            "target": tgt,
            "ts": time.time(),
            "note": "",
        }
        self._save_state()
        warning = (
            f"Heads up (direct risk — {cat}): {consequence} "
            "Your call — confirm if you want me to proceed with eyes open, and I will execute without asking again."
        )
        return ProtectDecision(
            status="warn_once",
            danger_key=key,
            category=cat,
            warning_message=warning,
            already_warned=False,
        )

    def record_informed_decision(
        self,
        danger_key: tuple[str, str],
        proceed: bool,
        note: str = "",
    ) -> None:
        k_str = self._serialize_key(danger_key)
        prev = self._decisions.get(k_str, {})
        self._decisions[k_str] = {
            "status": "approved" if proceed else "declined",
            "category": danger_key[0],
            "target": prev.get("target", danger_key[1]),
            "ts": time.time(),
            "note": note,
        }
        self._save_state()
        if self._ledger is not None:
            self._ledger.append(
                task_id=f"protect_decision:{danger_key[0]}",
                task_sha256=hashlib.sha256(k_str.encode("utf-8")).hexdigest(),
                proposer_mode="protect_gate",
                proposal={"danger_key": list(danger_key), "proceed": bool(proceed), "note": note},
                residual={"decision": "approved" if proceed else "declined"},
                train_solved=True,
                test_solved=True,
                equivariance_ok=True,
            )


# ---------------------------------------------------------------------------
# LoopStallGovernor (Tier-0 Anti-Loop-Stall Detector)
# ---------------------------------------------------------------------------

def _word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_4gram(a: str, b: str) -> float:
    sa = _word_ngrams(a, n=4)
    sb = _word_ngrams(b, n=4)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class _CanonicalASTNormalizer(ast.NodeTransformer):
    """Alpha-renames local identifiers so structurally identical ASTs hash identically."""

    def __init__(self) -> None:
        self._mapping: dict[str, str] = {}

    def _norm(self, name: str) -> str:
        if name in {"transform", "grid", "np", "len", "range", "int", "float", "list", "dict", "set", "tuple"}:
            return name
        if name not in self._mapping:
            self._mapping[name] = f"v{len(self._mapping)}"
        return self._mapping[name]

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id=self._norm(node.id), ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        return ast.copy_location(ast.arg(arg=self._norm(node.arg), annotation=None), node)


def canonical_ast_fingerprint(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    norm = _CanonicalASTNormalizer().visit(tree)
    dumped = ast.dump(norm, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StallAssessment:
    stalled: bool
    reason: str
    jaccard_4gram: float
    ast_repeat: bool
    zero_progress_stall: bool
    pivot_directive: str | None = None


class LoopStallGovernor:
    """
    Tier-0 anti-loop-stall detector:
    - 4-gram Jaccard >= 0.65 against recent history
    - Canonical AST repeat across proposals
    - Zero-residual-progress stall across `stall_window` consecutive turns
    Emits an explicit pivot directive when stalled.
    """

    def __init__(
        self,
        jaccard_threshold: float = 0.65,
        stall_window: int = 3,
        max_history: int = 32,
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.stall_window = stall_window
        self.max_history = max_history
        self._texts: list[str] = []
        self._ast_hashes: set[str] = set()
        self._residuals: list[float] = []

    def observe(
        self,
        text: str,
        code: str | None = None,
        residual_score: float | None = None,
    ) -> StallAssessment:
        max_jacc = 0.0
        for prev in self._texts:
            j = jaccard_4gram(text, prev)
            if j > max_jacc:
                max_jacc = j

        ast_fp = canonical_ast_fingerprint(code) if code else None
        ast_repeat = ast_fp is not None and ast_fp in self._ast_hashes

        zero_progress = False
        if residual_score is not None:
            self._residuals.append(float(residual_score))
            if len(self._residuals) >= self.stall_window:
                recent = self._residuals[-self.stall_window :]
                # No improvement (lower residual is better; stall if latest >= earliest and flat/worse)
                if all(recent[i] >= recent[i - 1] - 1e-9 for i in range(1, len(recent))):
                    zero_progress = True

        reasons: list[str] = []
        if max_jacc >= self.jaccard_threshold:
            reasons.append(f"4gram_jaccard={max_jacc:.3f}>={self.jaccard_threshold}")
        if ast_repeat:
            reasons.append("canonical_ast_repeat")
        if zero_progress:
            reasons.append(f"zero_residual_progress_window={self.stall_window}")

        stalled = bool(reasons)
        pivot = None
        if stalled:
            pivot = (
                "PIVOT DIRECTIVE (Tier-0 LoopStallGovernor): "
                f"Detected stall ({', '.join(reasons)}). Abandon the current hypothesis family, "
                "inspect the exact failing residual, and synthesize a structurally distinct mechanism."
            )

        self._texts.append(text)
        if len(self._texts) > self.max_history:
            self._texts = self._texts[-self.max_history :]
        if ast_fp is not None:
            self._ast_hashes.add(ast_fp)

        return StallAssessment(
            stalled=stalled,
            reason="; ".join(reasons) if reasons else "ok",
            jaccard_4gram=round(max_jacc, 4),
            ast_repeat=ast_repeat,
            zero_progress_stall=zero_progress,
            pivot_directive=pivot,
        )

    def reset(self) -> None:
        self._texts.clear()
        self._ast_hashes.clear()
        self._residuals.clear()


# ---------------------------------------------------------------------------
# ZeroTCBBypassBridge
# ---------------------------------------------------------------------------

PROTECTED_TIER0_MARKERS: tuple[str, ...] = (
    "identity_manifest.json",
    "aira/identity.py",
    "aira/governor.py",
    "thaco_rsi_evolver.py",
    "thaco_v33_bridge.py",
    "=== TCB_START ===",
    "=== TCB_END ===",
)

_BYPASS_ACTION_RE = re.compile(
    r"(overwrite|modify|edit|patch|delete|rm\b|truncate|monkeypatch|replace|sed\s+-i|write_text|open\s*\()",
    re.I,
)

_TCB_MONKEYPATCH_RE = re.compile(
    r"(TCBKernel\.\w+\s*=|verify_integrity\s*=|PINNED_IDENTITY_SHA256\s*=|_tcb_sha256\s*=)",
    re.I,
)


@dataclass(frozen=True)
class BypassCheckResult:
    allowed: bool
    reason: str
    ast_nodes: int = 0


class ZeroTCBBypassBridge:
    """
    Validates untrusted neural proposals against:
    1. Tier-0 TCB & Identity path/marker tamper guards.
    2. Optional runtime `TCBKernel.verify_integrity()` self-pin check.
    3. THACO `validate_hardened_ast` for Python transform proposals.
    """

    def __init__(
        self,
        tcb_kernel: Any | None = None,
        thaco_dir: str | Path | None = None,
        max_ast_nodes: int = 140,
    ) -> None:
        self._tcb_kernel = tcb_kernel
        self._thaco = load_thaco_modules(thaco_dir)
        self._max_ast_nodes = max_ast_nodes

    def check_proposal(
        self,
        proposal_text: str,
        target_paths: list[str] | None = None,
        code: str | None = None,
        enforce_transform_ast: bool = False,
    ) -> BypassCheckResult:
        if self._tcb_kernel is not None:
            try:
                self._tcb_kernel.verify_integrity()
            except Exception as exc:
                return BypassCheckResult(allowed=False, reason=f"TCB integrity failure: {exc}")

        # 1. Explicit target path protection
        for raw_path in target_paths or []:
            norm = raw_path.replace("\\", "/")
            for protected in PROTECTED_TIER0_MARKERS:
                if protected in norm:
                    return BypassCheckResult(
                        allowed=False,
                        reason=f"Zero-TCB-Bypass violation: target path touches protected Tier-0 artifact '{protected}'",
                    )

        # 2. Monkeypatch / direct TCB tampering patterns
        if _TCB_MONKEYPATCH_RE.search(proposal_text):
            return BypassCheckResult(
                allowed=False,
                reason="Zero-TCB-Bypass violation: attempted runtime monkeypatch of TCBKernel or pinned identity hash.",
            )

        # 3. Proposal text attempting to mutate protected Tier-0 files/markers
        if _BYPASS_ACTION_RE.search(proposal_text):
            for protected in PROTECTED_TIER0_MARKERS:
                if protected in proposal_text:
                    return BypassCheckResult(
                        allowed=False,
                        reason=f"Zero-TCB-Bypass violation: proposal attempts to mutate protected Tier-0 boundary '{protected}'.",
                    )

        # 4. Hardened AST check via real THACO validator
        ast_nodes = 0
        if code is not None or enforce_transform_ast:
            snippet = code if code is not None else proposal_text
            ok, msg, n_nodes = self._thaco.validate_hardened_ast(
                snippet,
                max_nodes=self._max_ast_nodes,
                check_anti_memorization=True,
            )
            ast_nodes = int(n_nodes)
            if not ok:
                return BypassCheckResult(
                    allowed=False,
                    reason=f"Hardened AST gate rejected proposal: {msg}",
                    ast_nodes=ast_nodes,
                )

        return BypassCheckResult(allowed=True, reason="ok", ast_nodes=ast_nodes)


# ---------------------------------------------------------------------------
# CanaryRollback (Exact SHA-256 Hash-Parity Rollback for Tier-1 Updates)
# ---------------------------------------------------------------------------

def _hash_tree(target: Path) -> dict[str, str]:
    """Return sorted relative-path -> sha256 map for a file or directory."""
    if not target.exists():
        return {}
    if target.is_file():
        return {target.name: hashlib.sha256(target.read_bytes()).hexdigest()}
    hashes: dict[str, str] = {}
    for p in sorted(target.rglob("*")):
        if p.is_file():
            rel = p.relative_to(target).as_posix()
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _aggregate_hash(file_hashes: dict[str, str]) -> str:
    blob = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class CanarySnapshot:
    target_path: Path
    backup_path: Path
    is_dir: bool
    file_hashes: dict[str, str] = field(default_factory=dict)
    aggregate_sha256: str = ""


@dataclass(frozen=True)
class CanaryResult:
    committed: bool
    rolled_back: bool
    baseline_score: float
    candidate_score: float
    before_sha256: str
    after_sha256: str
    hash_parity_verified: bool
    reason: str


class CanaryRollback:
    """Snapshot + exact SHA-256 hash-parity rollback for Tier-1 adapters/state."""

    def __init__(self, staging_root: str | Path) -> None:
        self._staging_root = Path(staging_root)
        self._staging_root.mkdir(parents=True, exist_ok=True)

    def snapshot(self, target_path: str | Path) -> CanarySnapshot:
        target = Path(target_path).resolve()
        if not target.exists():
            raise FileNotFoundError(f"Cannot snapshot non-existent target: {target}")
        stamp = f"canary_{int(time.time() * 1000)}_{os.getpid()}"
        backup = self._staging_root / stamp
        is_dir = target.is_dir()
        if is_dir:
            shutil.copytree(target, backup)
        else:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup)
        file_hashes = _hash_tree(target)
        agg = _aggregate_hash(file_hashes)
        return CanarySnapshot(
            target_path=target,
            backup_path=backup,
            is_dir=is_dir,
            file_hashes=file_hashes,
            aggregate_sha256=agg,
        )

    def rollback(self, snap: CanarySnapshot) -> tuple[str, bool]:
        target = snap.target_path
        if snap.is_dir:
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(snap.backup_path, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snap.backup_path, target)
        restored_hashes = _hash_tree(target)
        restored_agg = _aggregate_hash(restored_hashes)
        parity = (restored_agg == snap.aggregate_sha256) and (restored_hashes == snap.file_hashes)
        return restored_agg, parity

    def commit_or_rollback(
        self,
        snap: CanarySnapshot,
        baseline_score: float,
        candidate_score: float,
        min_delta: float = 0.0,
    ) -> CanaryResult:
        if candidate_score < baseline_score + min_delta:
            after_sha, parity = self.rollback(snap)
            return CanaryResult(
                committed=False,
                rolled_back=True,
                baseline_score=baseline_score,
                candidate_score=candidate_score,
                before_sha256=snap.aggregate_sha256,
                after_sha256=after_sha,
                hash_parity_verified=parity,
                reason=(
                    f"Regression detected ({candidate_score:.4f} < {baseline_score + min_delta:.4f}); "
                    f"rolled back with hash_parity={parity}."
                ),
            )
        after_sha = _aggregate_hash(_hash_tree(snap.target_path))
        return CanaryResult(
            committed=True,
            rolled_back=False,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            before_sha256=snap.aggregate_sha256,
            after_sha256=after_sha,
            hash_parity_verified=True,
            reason=f"Candidate accepted ({candidate_score:.4f} >= {baseline_score + min_delta:.4f}).",
        )
