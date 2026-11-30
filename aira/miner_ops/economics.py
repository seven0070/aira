"""
Bitcoin PoW mining economics, ASIC hardware profiles, and hashprice math.

Stdlib-only implementation using exact Bitcoin Proof-of-Work expected-value math:
    BTC / (TH/s * day) = (86400 * 1e12 / (difficulty * 2^32)) * (subsidy + fees)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

SECONDS_PER_DAY = 86_400.0
HASHES_PER_TH = 1e12
DIFFICULTY_1_TARGET_HASHES = float(2**32)
SATS_PER_BTC = 100_000_000.0


@dataclass(frozen=True)
class ASICProfile:
    name: str
    nominal_ths: float
    watts: float
    efficiency_j_th: float


ASIC_PROFILES: dict[str, ASICProfile] = {
    "antminer_s21_pro": ASICProfile(
        name="Antminer S21 Pro",
        nominal_ths=234.0,
        watts=3510.0,
        efficiency_j_th=15.0,
    ),
    "antminer_s21": ASICProfile(
        name="Antminer S21",
        nominal_ths=200.0,
        watts=3500.0,
        efficiency_j_th=17.5,
    ),
    "antminer_s19_xp": ASICProfile(
        name="Antminer S19 XP",
        nominal_ths=140.0,
        watts=3010.0,
        efficiency_j_th=21.5,
    ),
    "antminer_s19j_pro": ASICProfile(
        name="Antminer S19j Pro",
        nominal_ths=104.0,
        watts=3068.0,
        efficiency_j_th=29.5,
    ),
    "whatsminer_m60s": ASICProfile(
        name="WhatsMiner M60S",
        nominal_ths=186.0,
        watts=3441.0,
        efficiency_j_th=18.5,
    ),
    "bitaxe_gamma": ASICProfile(
        name="Bitaxe Gamma",
        nominal_ths=1.2,
        watts=18.0,
        efficiency_j_th=15.0,
    ),
}


@dataclass(frozen=True)
class NetworkSnapshot:
    btc_price_usd: float
    difficulty: float
    block_subsidy_btc: float = 3.125
    avg_tx_fees_btc: float = 0.05
    source: str = "manual"
    fetched_at: float | None = None


DEFAULT_FALLBACK_SNAPSHOT = NetworkSnapshot(
    btc_price_usd=95_000.0,
    difficulty=110_000_000_000_000.0,
    block_subsidy_btc=3.125,
    avg_tx_fees_btc=0.05,
    source="fallback",
    fetched_at=None,
)


@dataclass(frozen=True)
class Hashprice:
    btc_per_th_day: float
    sats_per_th_day: float
    usd_per_th_day: float


@dataclass(frozen=True)
class RigEconomics:
    gross_usd_day: float
    power_usd_day: float
    net_usd_day: float
    net_sats_day: float
    breakeven_usd_kwh: float
    efficiency_j_th: float
    profitable: bool


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "aira-miner-ops/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read().decode("utf-8")
    return json.loads(payload)


def fetch_live_network_snapshot(timeout: float = 5.0) -> NetworkSnapshot:
    """
    Fetch live BTC/USD price and Bitcoin network difficulty from public
    mempool.space / CoinGecko JSON APIs via stdlib urllib.request.
    Falls back cleanly to DEFAULT_FALLBACK_SNAPSHOT on any network or parse failure.
    """
    difficulty: float | None = None
    btc_price_usd: float | None = None
    sources: list[str] = []

    # 1. Difficulty from mempool.space
    for url, extractor in (
        (
            "https://mempool.space/api/v1/mining/hashrate/3d",
            lambda d: float(d["currentDifficulty"]) if isinstance(d, dict) and d.get("currentDifficulty") else None,
        ),
        (
            "https://mempool.space/api/v1/blocks",
            lambda d: float(d[0]["difficulty"]) if isinstance(d, list) and d and d[0].get("difficulty") else None,
        ),
    ):
        try:
            data = _http_get_json(url, timeout=timeout)
            val = extractor(data)
            if val is not None and val > 0:
                difficulty = val
                sources.append("mempool.space:difficulty")
                break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError):
            continue

    # 2. BTC/USD price from mempool.space then CoinGecko
    for url, label, extractor in (
        (
            "https://mempool.space/api/v1/prices",
            "mempool.space:price",
            lambda d: float(d["USD"]) if isinstance(d, dict) and d.get("USD") else None,
        ),
        (
            "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd",
            "coingecko:price",
            lambda d: float(d["bitcoin"]["usd"])
            if isinstance(d, dict) and isinstance(d.get("bitcoin"), dict) and d["bitcoin"].get("usd")
            else None,
        ),
    ):
        try:
            data = _http_get_json(url, timeout=timeout)
            val = extractor(data)
            if val is not None and val > 0:
                btc_price_usd = val
                sources.append(label)
                break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError):
            continue

    if difficulty is None and btc_price_usd is None:
        return DEFAULT_FALLBACK_SNAPSHOT

    return NetworkSnapshot(
        btc_price_usd=btc_price_usd if btc_price_usd is not None else DEFAULT_FALLBACK_SNAPSHOT.btc_price_usd,
        difficulty=difficulty if difficulty is not None else DEFAULT_FALLBACK_SNAPSHOT.difficulty,
        block_subsidy_btc=DEFAULT_FALLBACK_SNAPSHOT.block_subsidy_btc,
        avg_tx_fees_btc=DEFAULT_FALLBACK_SNAPSHOT.avg_tx_fees_btc,
        source="+".join(sources) if sources else "fallback",
        fetched_at=time.time(),
    )


def compute_hashprice(snapshot: NetworkSnapshot) -> Hashprice:
    """
    Compute expected Bitcoin mining revenue per TH/s per day using exact PoW math:
        btc_per_th_day = (86400 * 1e12 / (difficulty * 2^32)) * (subsidy + fees)
    """
    if snapshot.difficulty <= 0:
        raise ValueError(f"Network difficulty must be > 0, got {snapshot.difficulty}")
    if snapshot.btc_price_usd < 0:
        raise ValueError(f"BTC price must be >= 0, got {snapshot.btc_price_usd}")

    block_reward_btc = snapshot.block_subsidy_btc + snapshot.avg_tx_fees_btc
    btc_per_th_day = (SECONDS_PER_DAY * HASHES_PER_TH / (snapshot.difficulty * DIFFICULTY_1_TARGET_HASHES)) * block_reward_btc
    sats_per_th_day = btc_per_th_day * SATS_PER_BTC
    usd_per_th_day = btc_per_th_day * snapshot.btc_price_usd
    return Hashprice(
        btc_per_th_day=btc_per_th_day,
        sats_per_th_day=sats_per_th_day,
        usd_per_th_day=usd_per_th_day,
    )


def compute_rig_economics(
    rig_ths: float,
    rig_watts: float,
    snapshot: NetworkSnapshot,
    power_usd_kwh: float,
    pool_fee_pct: float = 1.0,
    stale_pct: float = 0.0,
) -> RigEconomics:
    """
    Compute daily gross revenue, power cost, net profit (USD & sats),
    break-even electricity price ($/kWh), efficiency (J/TH), and profitability.
    """
    if rig_ths < 0 or rig_watts < 0:
        raise ValueError(f"rig_ths ({rig_ths}) and rig_watts ({rig_watts}) must be >= 0")

    hp = compute_hashprice(snapshot)
    pool_keep = max(0.0, min(1.0, 1.0 - (pool_fee_pct / 100.0)))
    valid_share_keep = max(0.0, min(1.0, 1.0 - (stale_pct / 100.0)))
    effective_factor = pool_keep * valid_share_keep

    gross_usd_day = rig_ths * hp.usd_per_th_day * effective_factor
    kwh_per_day = (rig_watts / 1000.0) * 24.0
    power_usd_day = kwh_per_day * power_usd_kwh
    net_usd_day = gross_usd_day - power_usd_day
    net_sats_day = (net_usd_day / snapshot.btc_price_usd) * SATS_PER_BTC if snapshot.btc_price_usd > 0 else 0.0

    if kwh_per_day > 0:
        breakeven_usd_kwh = gross_usd_day / kwh_per_day
    else:
        breakeven_usd_kwh = float("inf") if gross_usd_day > 0 else 0.0

    efficiency_j_th = (rig_watts / rig_ths) if rig_ths > 0 else float("inf")
    profitable = net_usd_day > 0.0

    return RigEconomics(
        gross_usd_day=gross_usd_day,
        power_usd_day=power_usd_day,
        net_usd_day=net_usd_day,
        net_sats_day=net_sats_day,
        breakeven_usd_kwh=breakeven_usd_kwh,
        efficiency_j_th=efficiency_j_th,
        profitable=profitable,
    )
