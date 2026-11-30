"""Unified Aira-THACO sovereign co-scientist organism package."""

from .bridge import AiraThacoOrganism, OrganismResponse, ResidualsLog, resolve_default_model_path
from .governor import (
    BypassCheckResult,
    CanaryResult,
    CanaryRollback,
    CanarySnapshot,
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
    BehavioralPillar,
    IdentityIntegrityError,
    IdentityManifest,
    default_aira_manifest,
)
from .sleep_lora import (
    EWCPenalty,
    FROZEN_MODAL_PREFIXES,
    LANGUAGE_MODEL_LORA_SUFFIXES,
    SleepTrainReport,
    discover_language_model_lora_targets,
    freeze_non_language_modalities,
    run_sleep_lora_training,
)

__all__ = [
    "AiraThacoOrganism",
    "BehavioralPillar",
    "BypassCheckResult",
    "CanaryResult",
    "CanaryRollback",
    "CanarySnapshot",
    "DEFAULT_MANIFEST_PATH",
    "EWCPenalty",
    "FROZEN_MODAL_PREFIXES",
    "IdentityIntegrityError",
    "IdentityManifest",
    "LANGUAGE_MODEL_LORA_SUFFIXES",
    "LoopStallGovernor",
    "OrganismResponse",
    "PINNED_IDENTITY_SHA256",
    "ProtectDecision",
    "ProtectGate",
    "ResidualsLog",
    "SleepTrainReport",
    "StallAssessment",
    "ZeroTCBBypassBridge",
    "default_aira_manifest",
    "discover_language_model_lora_targets",
    "freeze_non_language_modalities",
    "load_thaco_modules",
    "resolve_default_model_path",
    "run_sleep_lora_training",
]
