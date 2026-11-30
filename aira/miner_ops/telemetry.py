"""
ASIC miner telemetry clients and Stratum v1 latency probe (stdlib-only).

Supports:
- CGMiner / Braiins OS+ / LuxOS TCP JSON-RPC (`summary`, `devs`, `pools`)
- Bitaxe / AxeOS HTTP REST (`/api/system/info`)
- Stratum v1 TCP latency probe (`mining.subscribe` RTT)
- Deterministic 6-rig mixed fleet simulator (`simulate_fleet`)
"""

from __future__ import annotations

import json
import random
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .economics import ASIC_PROFILES


@dataclass(frozen=True)
class RigTelemetry:
    rig_id: str
    host: str
    protocol: str
    model: str
    hashrate_ths: float
    nominal_ths: float
    power_watts: float
    temp_c: float
    fan_rpm: int
    accepted_shares: int
    rejected_shares: int
    stale_shares: int
    uptime_sec: int
    online: bool
    error: str | None = None

    @property
    def total_shares(self) -> int:
        return self.accepted_shares + self.rejected_shares + self.stale_shares

    @property
    def stale_pct(self) -> float:
        total = self.total_shares
        if total <= 0:
            return 0.0
        return (self.stale_shares / total) * 100.0

    @property
    def hashrate_ratio(self) -> float:
        if self.nominal_ths <= 0:
            return 0.0
        return self.hashrate_ths / self.nominal_ths


@dataclass(frozen=True)
class StratumProbeResult:
    host: str
    port: int
    reachable: bool
    connect_ms: float
    subscribe_rtt_ms: float
    extranonce1: str | None = None
    extranonce2_size: int | None = None
    error: str | None = None


def _cgminer_rpc(host: str, port: int, command: str, timeout: float = 3.0) -> dict[str, Any]:
    """Send a single CGMiner / Braiins OS+ / LuxOS JSON-RPC command over TCP."""
    payload = json.dumps({"command": command}).encode("utf-8")
    chunks: list[bytes] = []
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks).replace(b"\x00", b"").strip()
    if not raw:
        raise ValueError(f"Empty response from CGMiner command '{command}'")
    decoded = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(decoded, dict):
        raise ValueError(f"Expected JSON object from CGMiner '{command}', got {type(decoded).__name__}")
    return decoded


def _first_float(mapping: dict[str, Any], keys: tuple[str, ...], default: float = 0.0) -> float:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            try:
                return float(mapping[key])
            except (ValueError, TypeError):
                continue
    return default


def _first_int(mapping: dict[str, Any], keys: tuple[str, ...], default: int = 0) -> int:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            try:
                return int(float(mapping[key]))
            except (ValueError, TypeError):
                continue
    return default


def _extract_cgminer_hashrate_ths(summary: dict[str, Any]) -> float:
    for key in ("THS 5s", "THS av"):
        if key in summary and summary[key] is not None:
            return float(summary[key])
    for key in ("GHS 5s", "GHS av", "GHS 1m"):
        if key in summary and summary[key] is not None:
            return float(summary[key]) / 1000.0
    for key in ("MHS 5s", "MHS av", "MHS 1m"):
        if key in summary and summary[key] is not None:
            return float(summary[key]) / 1_000_000.0
    return 0.0


def query_cgminer_tcp(
    host: str,
    port: int = 4028,
    timeout: float = 3.0,
    rig_id: str | None = None,
    model: str | None = None,
    nominal_ths: float | None = None,
) -> RigTelemetry:
    """
    Query a CGMiner / Braiins OS+ / LuxOS ASIC over TCP JSON-RPC using
    `summary`, `devs`, and `pools` commands.
    """
    rid = rig_id or f"cgminer-{host}:{port}"
    try:
        summary_resp = _cgminer_rpc(host, port, "summary", timeout=timeout)
        devs_resp = _cgminer_rpc(host, port, "devs", timeout=timeout)
        pools_resp = _cgminer_rpc(host, port, "pools", timeout=timeout)

        summary_list = summary_resp.get("SUMMARY") or []
        summary = summary_list[0] if summary_list and isinstance(summary_list[0], dict) else {}
        devs_list = [d for d in (devs_resp.get("DEVS") or []) if isinstance(d, dict)]
        pools_list = [p for p in (pools_resp.get("POOLS") or []) if isinstance(p, dict)]
        status_list = summary_resp.get("STATUS") or []
        status0 = status_list[0] if status_list and isinstance(status_list[0], dict) else {}

        hashrate_ths = _extract_cgminer_hashrate_ths(summary)
        detected_model = (
            model
            or str(summary.get("Model") or status0.get("Description") or "CGMiner ASIC").strip()
        )
        eff_nominal_ths = nominal_ths if nominal_ths is not None else (hashrate_ths if hashrate_ths > 0 else 100.0)

        power_watts = _first_float(summary, ("Power", "Power Consumption", "Watt", "Watts"), default=0.0)
        if power_watts <= 0.0 and devs_list:
            power_watts = sum(_first_float(d, ("Power", "Watt", "Watts"), default=0.0) for d in devs_list)

        temps = [
            _first_float(d, ("Chip Temp Max", "Temperature", "Temp", "Board Temp"), default=0.0)
            for d in devs_list
        ]
        temps = [t for t in temps if t > 0]
        temp_c = max(temps) if temps else _first_float(summary, ("Temperature", "Temp Max"), default=0.0)

        fans = [
            _first_int(d, ("Fan Speed In", "Fan RPM", "Fan1", "Fan Speed"), default=0)
            for d in devs_list
        ]
        fans = [f for f in fans if f > 0]
        fan_rpm = max(fans) if fans else _first_int(summary, ("Fan Speed In", "Fan RPM", "Fan1"), default=0)

        accepted = _first_int(summary, ("Accepted",), default=0)
        rejected = _first_int(summary, ("Rejected",), default=0)
        stale = _first_int(summary, ("Stale",), default=0)
        if pools_list:
            pool_acc = sum(_first_int(p, ("Accepted",), default=0) for p in pools_list)
            pool_rej = sum(_first_int(p, ("Rejected",), default=0) for p in pools_list)
            pool_stale = sum(_first_int(p, ("Stale",), default=0) for p in pools_list)
            if accepted == 0 and pool_acc > 0:
                accepted = pool_acc
            if rejected == 0 and pool_rej > 0:
                rejected = pool_rej
            if stale == 0 and pool_stale > 0:
                stale = pool_stale

        uptime_sec = _first_int(summary, ("Elapsed", "Uptime"), default=0)

        return RigTelemetry(
            rig_id=rid,
            host=f"{host}:{port}",
            protocol="cgminer",
            model=detected_model,
            hashrate_ths=hashrate_ths,
            nominal_ths=eff_nominal_ths,
            power_watts=power_watts,
            temp_c=temp_c,
            fan_rpm=fan_rpm,
            accepted_shares=accepted,
            rejected_shares=rejected,
            stale_shares=stale,
            uptime_sec=uptime_sec,
            online=True,
            error=None,
        )
    except Exception as exc:
        return RigTelemetry(
            rig_id=rid,
            host=f"{host}:{port}",
            protocol="cgminer",
            model=model or "CGMiner ASIC",
            hashrate_ths=0.0,
            nominal_ths=nominal_ths or 0.0,
            power_watts=0.0,
            temp_c=0.0,
            fan_rpm=0,
            accepted_shares=0,
            rejected_shares=0,
            stale_shares=0,
            uptime_sec=0,
            online=False,
            error=str(exc),
        )


def query_bitaxe_http(
    host: str,
    port: int = 80,
    timeout: float = 3.0,
    rig_id: str | None = None,
    use_https: bool = False,
) -> RigTelemetry:
    """
    Query a Bitaxe / AxeOS miner over HTTP REST (`GET /api/system/info`).
    """
    scheme = "https" if use_https else "http"
    url = f"{scheme}://{host}:{port}/api/system/info"
    rid = rig_id or f"bitaxe-{host}:{port}"
    default_profile = ASIC_PROFILES["bitaxe_gamma"]
    try:
        req = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "User-Agent": "aira-miner-ops/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from Bitaxe API, got {type(data).__name__}")

        # AxeOS reports hashRate in GH/s
        hashrate_ghs = _first_float(data, ("hashRate", "hashrate", "hashRate_1m"), default=0.0)
        hashrate_ths = hashrate_ghs / 1000.0
        power_watts = _first_float(data, ("power", "powerWatts"), default=default_profile.watts)
        temp_c = _first_float(data, ("temp", "vrTemp", "temperature"), default=0.0)
        fan_rpm = _first_int(data, ("fanrpm", "fanRpm", "fan_rpm"), default=0)
        accepted = _first_int(data, ("sharesAccepted", "accepted"), default=0)
        rejected = _first_int(data, ("sharesRejected", "rejected"), default=0)
        stale = _first_int(data, ("sharesStale", "stale"), default=0)
        uptime_sec = _first_int(data, ("uptimeSeconds", "uptime"), default=0)

        asic_model = str(data.get("ASICModel") or data.get("boardVersion") or "").strip()
        model = f"Bitaxe ({asic_model})" if asic_model else default_profile.name
        nominal_ths = _first_float(data, ("expectedHashrate",), default=default_profile.nominal_ths * 1000.0) / 1000.0
        if nominal_ths <= 0:
            nominal_ths = default_profile.nominal_ths

        return RigTelemetry(
            rig_id=rid,
            host=f"{host}:{port}",
            protocol="bitaxe",
            model=model,
            hashrate_ths=hashrate_ths,
            nominal_ths=nominal_ths,
            power_watts=power_watts,
            temp_c=temp_c,
            fan_rpm=fan_rpm,
            accepted_shares=accepted,
            rejected_shares=rejected,
            stale_shares=stale,
            uptime_sec=uptime_sec,
            online=True,
            error=None,
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, TypeError) as exc:
        return RigTelemetry(
            rig_id=rid,
            host=f"{host}:{port}",
            protocol="bitaxe",
            model=default_profile.name,
            hashrate_ths=0.0,
            nominal_ths=default_profile.nominal_ths,
            power_watts=0.0,
            temp_c=0.0,
            fan_rpm=0,
            accepted_shares=0,
            rejected_shares=0,
            stale_shares=0,
            uptime_sec=0,
            online=False,
            error=str(exc),
        )


def probe_stratum_v1(
    host: str,
    port: int = 3333,
    timeout: float = 3.0,
    user_agent: str = "aira-miner-ops/1.0",
) -> StratumProbeResult:
    """
    Measure TCP connect latency and Stratum v1 `mining.subscribe` JSON-RPC RTT.
    """
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            connect_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            sock.settimeout(timeout)

            req_line = json.dumps(
                {"id": 1, "method": "mining.subscribe", "params": [user_agent]}
            ).encode("utf-8") + b"\n"

            t1 = time.perf_counter()
            sock.sendall(req_line)

            buf = bytearray()
            while b"\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            subscribe_rtt_ms = max(0.0, (time.perf_counter() - t1) * 1000.0)

        line = bytes(buf).split(b"\n", 1)[0].strip()
        if not line:
            return StratumProbeResult(
                host=host,
                port=port,
                reachable=False,
                connect_ms=connect_ms,
                subscribe_rtt_ms=subscribe_rtt_ms,
                error="Empty response to mining.subscribe",
            )

        resp = json.loads(line.decode("utf-8", errors="replace"))
        if not isinstance(resp, dict):
            return StratumProbeResult(
                host=host,
                port=port,
                reachable=False,
                connect_ms=connect_ms,
                subscribe_rtt_ms=subscribe_rtt_ms,
                error="Invalid JSON-RPC response format",
            )
        if resp.get("error"):
            return StratumProbeResult(
                host=host,
                port=port,
                reachable=False,
                connect_ms=connect_ms,
                subscribe_rtt_ms=subscribe_rtt_ms,
                error=str(resp["error"]),
            )

        result = resp.get("result")
        extranonce1: str | None = None
        extranonce2_size: int | None = None
        if isinstance(result, list) and len(result) >= 3:
            extranonce1 = str(result[1]) if result[1] is not None else None
            try:
                extranonce2_size = int(result[2]) if result[2] is not None else None
            except (ValueError, TypeError):
                extranonce2_size = None

        return StratumProbeResult(
            host=host,
            port=port,
            reachable=True,
            connect_ms=round(connect_ms, 3),
            subscribe_rtt_ms=round(subscribe_rtt_ms, 3),
            extranonce1=extranonce1,
            extranonce2_size=extranonce2_size,
            error=None,
        )
    except Exception as exc:
        elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        return StratumProbeResult(
            host=host,
            port=port,
            reachable=False,
            connect_ms=round(elapsed_ms, 3),
            subscribe_rtt_ms=0.0,
            error=str(exc),
        )


def simulate_fleet(seed: int = 42) -> list[RigTelemetry]:
    """
    Generate a deterministic, realistic 6-rig mixed ASIC fleet covering all
    6 ASIC_PROFILES, including:
    - One over-temperature rig (S19 XP) for thermal curtailment testing
    - One stale-share & degraded-hashrate rig (WhatsMiner M60S) for alert testing
    - One older lower-efficiency rig (S19j Pro) that trips economic curtailment at ~$0.08/kWh
    """
    rng = random.Random(seed)

    def _jitter(base: float, frac: float = 0.015) -> float:
        return round(base * (1.0 + rng.uniform(-frac, frac)), 2)

    s21_pro = ASIC_PROFILES["antminer_s21_pro"]
    s21 = ASIC_PROFILES["antminer_s21"]
    s19_xp = ASIC_PROFILES["antminer_s19_xp"]
    s19j_pro = ASIC_PROFILES["antminer_s19j_pro"]
    m60s = ASIC_PROFILES["whatsminer_m60s"]
    bitaxe = ASIC_PROFILES["bitaxe_gamma"]

    return [
        RigTelemetry(
            rig_id="rig-s21pro-01",
            host="10.0.1.11:4028",
            protocol="cgminer",
            model=s21_pro.name,
            hashrate_ths=_jitter(s21_pro.nominal_ths, 0.01),
            nominal_ths=s21_pro.nominal_ths,
            power_watts=_jitter(s21_pro.watts, 0.01),
            temp_c=round(63.5 + rng.uniform(-1.5, 1.5), 1),
            fan_rpm=int(4800 + rng.randint(-150, 150)),
            accepted_shares=18_400 + rng.randint(0, 500),
            rejected_shares=42 + rng.randint(0, 10),
            stale_shares=75 + rng.randint(0, 20),  # ~0.4% stale
            uptime_sec=172_800 + rng.randint(0, 3600),
            online=True,
        ),
        RigTelemetry(
            rig_id="rig-s21-02",
            host="10.0.1.12:4028",
            protocol="cgminer",
            model=s21.name,
            hashrate_ths=_jitter(s21.nominal_ths, 0.01),
            nominal_ths=s21.nominal_ths,
            power_watts=_jitter(s21.watts, 0.01),
            temp_c=round(67.0 + rng.uniform(-1.5, 1.5), 1),
            fan_rpm=int(5100 + rng.randint(-150, 150)),
            accepted_shares=15_200 + rng.randint(0, 500),
            rejected_shares=38 + rng.randint(0, 10),
            stale_shares=90 + rng.randint(0, 20),  # ~0.6% stale
            uptime_sec=165_000 + rng.randint(0, 3600),
            online=True,
        ),
        RigTelemetry(
            rig_id="rig-s19xp-03",
            host="10.0.1.13:4028",
            protocol="cgminer",
            model=s19_xp.name,
            hashrate_ths=_jitter(s19_xp.nominal_ths, 0.015),
            nominal_ths=s19_xp.nominal_ths,
            power_watts=_jitter(s19_xp.watts, 0.01),
            temp_c=round(85.2 + rng.uniform(0.0, 1.8), 1),  # Hot rig -> CURTAIL_THERMAL
            fan_rpm=6450,
            accepted_shares=11_100 + rng.randint(0, 400),
            rejected_shares=35 + rng.randint(0, 10),
            stale_shares=80 + rng.randint(0, 20),
            uptime_sec=98_400 + rng.randint(0, 3600),
            online=True,
        ),
        RigTelemetry(
            rig_id="rig-s19jpro-04",
            host="10.0.1.14:4028",
            protocol="cgminer",
            model=s19j_pro.name,
            hashrate_ths=_jitter(s19j_pro.nominal_ths, 0.01),
            nominal_ths=s19j_pro.nominal_ths,
            power_watts=_jitter(s19j_pro.watts, 0.01),
            temp_c=round(69.5 + rng.uniform(-1.0, 1.0), 1),
            fan_rpm=5400,
            accepted_shares=9_200 + rng.randint(0, 300),
            rejected_shares=29 + rng.randint(0, 10),
            stale_shares=65 + rng.randint(0, 15),
            uptime_sec=210_000 + rng.randint(0, 3600),
            online=True,
        ),
        RigTelemetry(
            rig_id="rig-m60s-05",
            host="10.0.1.15:4028",
            protocol="cgminer",
            model=m60s.name,
            hashrate_ths=round(m60s.nominal_ths * (0.72 + rng.uniform(-0.02, 0.02)), 2),  # Degraded hashrate (~72%)
            nominal_ths=m60s.nominal_ths,
            power_watts=_jitter(m60s.watts * 0.92, 0.01),
            temp_c=round(71.0 + rng.uniform(-1.0, 1.0), 1),
            fan_rpm=5600,
            accepted_shares=9_400,
            rejected_shares=210,
            stale_shares=390,  # ~3.9% stale -> ALERT_DEGRADED
            uptime_sec=41_200 + rng.randint(0, 1800),
            online=True,
        ),
        RigTelemetry(
            rig_id="rig-bitaxe-06",
            host="10.0.1.20:80",
            protocol="bitaxe",
            model=bitaxe.name,
            hashrate_ths=round(bitaxe.nominal_ths * (1.0 + rng.uniform(-0.02, 0.02)), 3),
            nominal_ths=bitaxe.nominal_ths,
            power_watts=round(bitaxe.watts * (1.0 + rng.uniform(-0.02, 0.02)), 2),
            temp_c=round(57.5 + rng.uniform(-1.5, 1.5), 1),
            fan_rpm=3200 + rng.randint(-100, 100),
            accepted_shares=1_420 + rng.randint(0, 100),
            rejected_shares=2,
            stale_shares=5,  # ~0.35% stale
            uptime_sec=86_400 + rng.randint(0, 3600),
            online=True,
        ),
    ]
