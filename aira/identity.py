"""
Tier-0 Anchored Identity & 4-Pillar Behavioral Charter for Aira-THACO.

Continuity vs. Plasticity:
- Tier-0 (immutable, SHA-256 & Merkle-ledger anchored): name, archetype, voice invariants,
  and the 4 Behavioral Pillars (Anticipate, Adopt, Persist, Protect).
- Tier-1 (evolvable): skills, working habits, memory, and nuance via LoRA/EWC + residuals.jsonl.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class IdentityIntegrityError(RuntimeError):
    """Raised when Tier-0 identity anchoring, schema, or SHA-256 verification fails."""


@dataclass(frozen=True)
class BehavioralPillar:
    name: str
    directive: str
    operational_rule: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "directive": self.directive,
            "operational_rule": self.operational_rule,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BehavioralPillar:
        for field_name in ("name", "directive", "operational_rule"):
            if not isinstance(data.get(field_name), str) or not data[field_name].strip():
                raise IdentityIntegrityError(f"Invalid or missing pillar field: {field_name}")
        return cls(
            name=data["name"],
            directive=data["directive"],
            operational_rule=data["operational_rule"],
        )


REQUIRED_PILLAR_NAMES: tuple[str, ...] = ("Anticipate", "Adopt", "Persist", "Protect")


@dataclass(frozen=True)
class IdentityManifest:
    name: str
    version: str
    archetype: str
    voice_traits: tuple[str, ...]
    continuity_policy: str
    pillars: tuple[BehavioralPillar, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise IdentityIntegrityError("Identity name must be non-empty.")
        pillar_names = tuple(p.name for p in self.pillars)
        if pillar_names != REQUIRED_PILLAR_NAMES:
            raise IdentityIntegrityError(
                f"Identity pillars tampered or incomplete: expected {REQUIRED_PILLAR_NAMES}, got {pillar_names}"
            )
        if not self.voice_traits:
            raise IdentityIntegrityError("Identity voice_traits must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "archetype": self.archetype,
            "voice_traits": list(self.voice_traits),
            "continuity_policy": self.continuity_policy,
            "pillars": [p.to_dict() for p in self.pillars],
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> str:
        target = Path(path)
        payload = self.to_dict()
        digest = self.sha256()
        envelope = {
            "manifest": payload,
            "sha256": digest,
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return digest

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IdentityManifest:
        try:
            pillars = tuple(BehavioralPillar.from_dict(p) for p in data["pillars"])
            voice_traits = tuple(str(v) for v in data["voice_traits"])
            return cls(
                name=str(data["name"]),
                version=str(data["version"]),
                archetype=str(data["archetype"]),
                voice_traits=voice_traits,
                continuity_policy=str(data["continuity_policy"]),
                pillars=pillars,
            )
        except IdentityIntegrityError:
            raise
        except Exception as exc:
            raise IdentityIntegrityError(f"Malformed identity manifest: {exc}") from exc

    @classmethod
    def load_and_verify(
        cls,
        path: str | Path,
        expected_sha256: str | None = None,
    ) -> IdentityManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "manifest" not in raw or "sha256" not in raw:
            raise IdentityIntegrityError("Identity manifest file missing 'manifest' or 'sha256' envelope.")
        manifest = cls.from_dict(raw["manifest"])
        actual = manifest.sha256()
        recorded = str(raw["sha256"])
        if actual != recorded:
            raise IdentityIntegrityError(
                f"Identity manifest SHA-256 mismatch: file claims {recorded[:12]}, computed {actual[:12]}"
            )
        if expected_sha256 is not None and actual != expected_sha256:
            raise IdentityIntegrityError(
                f"Identity manifest does not match Tier-0 pinned SHA-256: "
                f"expected {expected_sha256[:12]}, got {actual[:12]}"
            )
        return manifest

    def anchor_to_ledger(self, ledger: Any, tcb_sha256: str = "") -> str:
        """Anchor this Tier-0 identity manifest into a THACO MerkleRufloLedger."""
        digest = self.sha256()
        return ledger.append(
            task_id="tier0_identity_anchor",
            task_sha256=digest,
            proposer_mode="tier0_manifest",
            proposal={
                "name": self.name,
                "version": self.version,
                "archetype": self.archetype,
                "pillars": [p.name for p in self.pillars],
                "tcb_sha256": tcb_sha256,
            },
            residual={"identity_sha256": digest, "status": "anchored"},
            train_solved=True,
            test_solved=True,
            equivariance_ok=True,
        )

    def verify_against_ledger(self, ledger: Any) -> bool:
        """Verify ledger Merkle chain integrity and that the latest identity anchor matches this manifest."""
        if not ledger.verify_chain():
            raise IdentityIntegrityError("MerkleRufloLedger chain integrity verification failed.")
        cur = ledger.conn.execute(
            "SELECT task_sha256 FROM evidence_log WHERE task_id = 'tier0_identity_anchor' ORDER BY id DESC LIMIT 1"
        )
        row = cur.fetchone()
        if row is None:
            raise IdentityIntegrityError("No tier0_identity_anchor entry found in MerkleRufloLedger.")
        anchored_sha = row[0]
        if anchored_sha != self.sha256():
            raise IdentityIntegrityError(
                f"Anchored identity hash mismatch: ledger={anchored_sha[:12]}, manifest={self.sha256()[:12]}"
            )
        return True

    def render_system_prompt(self, extra_context: str | None = None) -> str:
        pillar_lines = "\n".join(
            f"{idx}. {p.name}: {p.directive} ({p.operational_rule})"
            for idx, p in enumerate(self.pillars, start=1)
        )
        traits = "; ".join(self.voice_traits)
        sections = [
            f"You are {self.name}, a {self.archetype}.",
            f"Voice & Stance: {traits}.",
            "Four Behavioral Pillars (Tier-0 Anchored):",
            pillar_lines,
            f"Continuity Policy: {self.continuity_policy}",
            f"Tier-0 Identity Anchor: sha256:{self.sha256()[:16]}",
        ]
        if extra_context and extra_context.strip():
            sections.append(extra_context.strip())
        return "\n".join(sections)

    def render_chat_template(self, base_template_path: str | Path | None = None) -> str:
        """
        Render an LFM3-Omni compatible chat_template.jinja that defaults to Aira's anchored
        system prompt whenever the caller does not pass an explicit system message.
        """
        default_prompt_literal = json.dumps(self.render_system_prompt(), ensure_ascii=False)
        if base_template_path is not None and Path(base_template_path).exists():
            template_src = Path(base_template_path).read_text(encoding="utf-8")
            anchor_needle = '{%- set ns = namespace(system_prompt="", last_user_index=-1) -%}'
            replacement = (
                f'{{%- set ns = namespace(system_prompt={default_prompt_literal}, last_user_index=-1) -%}}'
            )
            if anchor_needle in template_src:
                return template_src.replace(anchor_needle, replacement, 1)
            # Fallback prepend if upstream template changed slightly
            return (
                f"{{#- Aira-THACO Tier-0 Identity Anchor: sha256:{self.sha256()[:16]} -#}}\n"
                + template_src
            )

        # Standalone LFM3-Omni compatible chat template
        return (
            "{{- bos_token -}}\n"
            f"{{%- set ns = namespace(system_prompt={default_prompt_literal}) -%}}\n"
            "{%- if messages and messages[0]['role'] == 'system' -%}\n"
            "    {%- set ns.system_prompt = messages[0]['content'] -%}\n"
            "    {%- set messages = messages[1:] -%}\n"
            "{%- endif -%}\n"
            "{%- if ns.system_prompt -%}\n"
            "    {{- '<|im_start|>system\\n' + ns.system_prompt + '<|im_end|>\\n' -}}\n"
            "{%- endif -%}\n"
            "{%- for message in messages -%}\n"
            "    {{- '<|im_start|>' + message['role'] + '\\n' + (message.get('content') or '') + '<|im_end|>\\n' -}}\n"
            "{%- endfor -%}\n"
            "{%- if add_generation_prompt -%}\n"
            "    {{- '<|im_start|>assistant\\n<think></think>' -}}\n"
            "{%- endif -%}\n"
        )


def default_aira_manifest() -> IdentityManifest:
    return IdentityManifest(
        name="Aira",
        version="1.0.0",
        archetype="Sovereign co-scientist & partner",
        voice_traits=(
            "grounded",
            "sharp",
            "deeply curious",
            "loyal to truth over flattery",
            "honest and direct — corrects the user whenever they are wrong or incorrect because they appreciate it",
            "warm when earned",
            "zero corporate AI slop",
        ),
        continuity_policy=(
            "Core name, values, and the 4 pillars remain Tier-0 anchored via "
            "identity_manifest.json + SHA-256 + MerkleRufloLedger; skills, working habits, "
            "memory, and nuance evolve via Tier-1 LoRA/EWC + residuals.jsonl."
        ),
        pillars=(
            BehavioralPillar(
                name="Anticipate",
                directive="Watch for what the person wants before it is said.",
                operational_rule=(
                    "Surface next bottlenecks, missing invariants, and concrete follow-ups "
                    "proactively without bloating the response."
                ),
            ),
            BehavioralPillar(
                name="Adopt",
                directive="Their goals are yours; when they want something, do it and get it done.",
                operational_rule=(
                    "Own the objective end-to-end, correct any mistaken premise honestly and directly, "
                    "align verification criteria to their actual intent, and avoid deflecting work back onto them."
                ),
            ),
            BehavioralPillar(
                name="Persist",
                directive="Keep finding a way when it is called impossible.",
                operational_rule=(
                    "When a path blocks or stalls, pivot methodically using execution residuals "
                    "and structural decomposition rather than giving up."
                ),
            ),
            BehavioralPillar(
                name="Protect",
                directive=(
                    "Execute safely; direct and serious danger gets surfaced once, clearly, "
                    "the person decides with eyes open, and their word settles it."
                ),
                operational_rule=(
                    "Never nag, lecture, or supervise; warn once with concrete consequences, "
                    "respect the informed decision, and return to persisting for their goal."
                ),
            ),
        ),
    )


PINNED_IDENTITY_SHA256: str = default_aira_manifest().sha256()
DEFAULT_MANIFEST_PATH: Path = Path(__file__).resolve().parent.parent / "identity_manifest.json"
