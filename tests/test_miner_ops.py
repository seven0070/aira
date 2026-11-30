"""
Deterministic unit tests for `aira.miner_ops` (economics, telemetry,
Stratum v1 probe, curtailment engine, ProtectGate guard, and CLI).
"""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import socketserver
import threading
import unittest
import urllib.error
from unittest import mock

from aira.cli import main as aira_cli_main
from aira.governor import ProtectGate
from aira.miner_ops import (
    ACTION_ALERT_DEGRADED,
    ACTION_CURTAIL_ECONOMIC,
    ACTION_CURTAIL_THERMAL,
    ACTION_RUN,
    ACTION_THROTTLE,
    ASIC_PROFILES,
    DEFAULT_FALLBACK_SNAPSHOT,
    CurtailmentEngine,
    CurtailmentPolicy,
    NetworkSnapshot,
    RigTelemetry,
    apply_curtailment_actions,
    compute_hashprice,
    compute_rig_economics,
    fetch_live_network_snapshot,
    probe_stratum_v1,
    query_bitaxe_http,
    query_cgminer_tcp,
    simulate_fleet,
)
from aira.miner_ops.cli import main as miner_ops_cli_main


class _ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class _ReusableHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class TestMinerOpsEconomics(unittest.TestCase):
    def test_01_asic_profiles_real_specs(self) -> None:
        expected = {
            "antminer_s21_pro": ("Antminer S21 Pro", 234.0, 3510.0),
            "antminer_s21": ("Antminer S21", 200.0, 3500.0),
            "antminer_s19_xp": ("Antminer S19 XP", 140.0, 3010.0),
            "antminer_s19j_pro": ("Antminer S19j Pro", 104.0, 3068.0),
            "whatsminer_m60s": ("WhatsMiner M60S", 186.0, 3441.0),
            "bitaxe_gamma": ("Bitaxe Gamma", 1.2, 18.0),
        }
        self.assertEqual(set(ASIC_PROFILES.keys()), set(expected.keys()))
        for key, (name, ths, watts) in expected.items():
            prof = ASIC_PROFILES[key]
            self.assertEqual(prof.name, name)
            self.assertAlmostEqual(prof.nominal_ths, ths, places=4)
            self.assertAlmostEqual(prof.watts, watts, places=4)
            self.assertAlmostEqual(prof.efficiency_j_th, watts / ths, places=2)

    def test_02_exact_hashprice_pow_math(self) -> None:
        snap = NetworkSnapshot(
            btc_price_usd=100_000.0,
            difficulty=100_000_000_000_000.0,
            block_subsidy_btc=3.125,
            avg_tx_fees_btc=0.075,
        )
        hp = compute_hashprice(snap)
        expected_btc = (86_400.0 * 1e12 / (100e12 * (2**32))) * 3.2
        self.assertAlmostEqual(hp.btc_per_th_day, expected_btc, places=14)
        self.assertAlmostEqual(hp.sats_per_th_day, expected_btc * 1e8, places=6)
        self.assertAlmostEqual(hp.usd_per_th_day, expected_btc * 100_000.0, places=9)

    def test_03_rig_economics_and_breakeven_math(self) -> None:
        snap = NetworkSnapshot(
            btc_price_usd=95_000.0,
            difficulty=110_000_000_000_000.0,
            block_subsidy_btc=3.125,
            avg_tx_fees_btc=0.05,
        )
        s21_pro = ASIC_PROFILES["antminer_s21_pro"]
        econ = compute_rig_economics(
            rig_ths=s21_pro.nominal_ths,
            rig_watts=s21_pro.watts,
            snapshot=snap,
            power_usd_kwh=0.08,
            pool_fee_pct=1.0,
            stale_pct=0.0,
        )
        kwh_day = (s21_pro.watts / 1000.0) * 24.0
        self.assertAlmostEqual(econ.power_usd_day, kwh_day * 0.08, places=8)
        self.assertAlmostEqual(econ.net_usd_day, econ.gross_usd_day - econ.power_usd_day, places=8)
        self.assertAlmostEqual(econ.breakeven_usd_kwh, econ.gross_usd_day / kwh_day, places=8)
        self.assertAlmostEqual(econ.efficiency_j_th, 15.0, places=6)
        self.assertTrue(econ.profitable)

        # At exact break-even power price, net_usd_day == 0 and profitable == False
        at_be = compute_rig_economics(
            rig_ths=s21_pro.nominal_ths,
            rig_watts=s21_pro.watts,
            snapshot=snap,
            power_usd_kwh=econ.breakeven_usd_kwh,
            pool_fee_pct=1.0,
            stale_pct=0.0,
        )
        self.assertAlmostEqual(at_be.net_usd_day, 0.0, places=8)
        self.assertFalse(at_be.profitable)

        # Stale shares reduce gross revenue linearly
        with_stale = compute_rig_economics(
            rig_ths=s21_pro.nominal_ths,
            rig_watts=s21_pro.watts,
            snapshot=snap,
            power_usd_kwh=0.08,
            pool_fee_pct=1.0,
            stale_pct=5.0,
        )
        self.assertAlmostEqual(with_stale.gross_usd_day, econ.gross_usd_day * 0.95, places=8)

    def test_04_fetch_live_network_snapshot_fallback_and_mock_success(self) -> None:
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            snap = fetch_live_network_snapshot(timeout=0.5)
        self.assertEqual(snap, DEFAULT_FALLBACK_SNAPSHOT)

        class _FakeResp:
            def __init__(self, body: dict) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def _fake_urlopen(req, timeout=5.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "mining/hashrate" in url:
                return _FakeResp({"currentDifficulty": 112_500_000_000_000.0})
            if "v1/prices" in url:
                return _FakeResp({"USD": 98_750.0})
            raise urllib.error.URLError("unexpected url")

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            live = fetch_live_network_snapshot(timeout=1.0)
        self.assertAlmostEqual(live.difficulty, 112_500_000_000_000.0)
        self.assertAlmostEqual(live.btc_price_usd, 98_750.0)
        self.assertIn("mempool.space", live.source)


class TestMinerOpsTelemetryAndProbes(unittest.TestCase):
    def test_05_simulate_fleet_determinism_and_anomalies(self) -> None:
        fleet_a = simulate_fleet(seed=42)
        fleet_b = simulate_fleet(seed=42)
        self.assertEqual(fleet_a, fleet_b)
        self.assertEqual(len(fleet_a), 6)
        self.assertTrue(any(r.temp_c >= 82.0 for r in fleet_a))
        self.assertTrue(any(r.stale_pct > 2.0 and r.hashrate_ratio < 0.85 for r in fleet_a))

    def test_06_mock_cgminer_tcp_json_rpc(self) -> None:
        class _CGHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                raw = self.request.recv(4096).decode("utf-8")
                cmd = json.loads(raw).get("command")
                if cmd == "summary":
                    resp = {
                        "STATUS": [{"STATUS": "S", "Description": "Antminer S21 Pro"}],
                        "SUMMARY": [
                            {
                                "GHS 5s": 234_500.0,
                                "Power": 3505.0,
                                "Accepted": 12000,
                                "Rejected": 15,
                                "Stale": 25,
                                "Elapsed": 86400,
                            }
                        ],
                    }
                elif cmd == "devs":
                    resp = {
                        "DEVS": [
                            {"Temperature": 63.5, "Fan Speed In": 4700},
                            {"Temperature": 66.2, "Fan Speed In": 4950},
                        ]
                    }
                elif cmd == "pools":
                    resp = {"POOLS": [{"Accepted": 12000, "Rejected": 15, "Stale": 25}]}
                else:
                    resp = {"STATUS": [{"STATUS": "E"}]}
                self.request.sendall(json.dumps(resp).encode("utf-8") + b"\x00")

        server = _ReusableTCPServer(("127.0.0.1", 0), _CGHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            rig = query_cgminer_tcp("127.0.0.1", port=port, timeout=2.0, rig_id="test-s21pro", nominal_ths=234.0)
        finally:
            server.shutdown()
            server.server_close()

        self.assertTrue(rig.online)
        self.assertEqual(rig.protocol, "cgminer")
        self.assertEqual(rig.model, "Antminer S21 Pro")
        self.assertAlmostEqual(rig.hashrate_ths, 234.5, places=3)
        self.assertAlmostEqual(rig.power_watts, 3505.0, places=2)
        self.assertAlmostEqual(rig.temp_c, 66.2, places=2)
        self.assertEqual(rig.fan_rpm, 4950)
        self.assertEqual(rig.accepted_shares, 12000)
        self.assertEqual(rig.stale_shares, 25)
        self.assertEqual(rig.uptime_sec, 86400)

        # Unreachable port returns offline RigTelemetry cleanly
        offline = query_cgminer_tcp("127.0.0.1", port=1, timeout=0.2)
        self.assertFalse(offline.online)
        self.assertIsNotNone(offline.error)

    def test_07_mock_bitaxe_http_rest(self) -> None:
        class _BitaxeHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path != "/api/system/info":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(
                    {
                        "ASICModel": "BM1370",
                        "hashRate": 1210.0,
                        "expectedHashrate": 1200.0,
                        "power": 17.8,
                        "temp": 58.4,
                        "fanrpm": 3350,
                        "sharesAccepted": 840,
                        "sharesRejected": 2,
                        "sharesStale": 3,
                        "uptimeSeconds": 43200,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = _ReusableHTTPServer(("127.0.0.1", 0), _BitaxeHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            rig = query_bitaxe_http("127.0.0.1", port=port, timeout=2.0, rig_id="test-bitaxe")
        finally:
            server.shutdown()
            server.server_close()

        self.assertTrue(rig.online)
        self.assertEqual(rig.protocol, "bitaxe")
        self.assertIn("BM1370", rig.model)
        self.assertAlmostEqual(rig.hashrate_ths, 1.21, places=4)
        self.assertAlmostEqual(rig.power_watts, 17.8, places=2)
        self.assertAlmostEqual(rig.temp_c, 58.4, places=2)
        self.assertEqual(rig.fan_rpm, 3350)
        self.assertEqual(rig.accepted_shares, 840)
        self.assertEqual(rig.stale_shares, 3)

    def test_08_mock_stratum_v1_tcp_probe(self) -> None:
        class _StratumHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                line = self.request.recv(4096).decode("utf-8").strip()
                req = json.loads(line)
                if req.get("method") == "mining.subscribe":
                    resp = {
                        "id": req.get("id", 1),
                        "result": [
                            [["mining.set_difficulty", "deadbeef"], ["mining.notify", "cafebabe"]],
                            "08000002",
                            4,
                        ],
                        "error": None,
                    }
                    self.request.sendall(json.dumps(resp).encode("utf-8") + b"\n")

        server = _ReusableTCPServer(("127.0.0.1", 0), _StratumHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            res = probe_stratum_v1("127.0.0.1", port=port, timeout=2.0)
        finally:
            server.shutdown()
            server.server_close()

        self.assertTrue(res.reachable)
        self.assertGreaterEqual(res.connect_ms, 0.0)
        self.assertGreaterEqual(res.subscribe_rtt_ms, 0.0)
        self.assertEqual(res.extranonce1, "08000002")
        self.assertEqual(res.extranonce2_size, 4)
        self.assertIsNone(res.error)


class TestCurtailmentEngineAndProtectGate(unittest.TestCase):
    def _make_rig(self, **overrides: object) -> RigTelemetry:
        base = dict(
            rig_id="rig-test",
            host="10.0.0.1:4028",
            protocol="cgminer",
            model="Antminer S21",
            hashrate_ths=200.0,
            nominal_ths=200.0,
            power_watts=3500.0,
            temp_c=65.0,
            fan_rpm=5000,
            accepted_shares=10000,
            rejected_shares=10,
            stale_shares=20,
            uptime_sec=86400,
            online=True,
            error=None,
        )
        base.update(overrides)
        return RigTelemetry(**base)  # type: ignore[arg-type]

    def test_09_curtailment_decisions_all_actions(self) -> None:
        snap = DEFAULT_FALLBACK_SNAPSHOT
        policy = CurtailmentPolicy(power_usd_kwh=0.08)
        engine = CurtailmentEngine()

        healthy = self._make_rig(rig_id="r-run")
        warm = self._make_rig(rig_id="r-throttle", temp_c=77.5)
        hot = self._make_rig(rig_id="r-thermal", temp_c=84.0)
        unprofitable = self._make_rig(
            rig_id="r-econ",
            model="Antminer S19j Pro",
            hashrate_ths=104.0,
            nominal_ths=104.0,
            power_watts=3068.0,
        )
        stale_degraded = self._make_rig(rig_id="r-degraded", hashrate_ths=150.0, stale_shares=350)
        offline = self._make_rig(rig_id="r-offline", online=False, error="timeout")

        ev = engine.evaluate_fleet([healthy, warm, hot, unprofitable, stale_degraded, offline], snap, policy)
        by_id = {a.rig_id: a for a in ev.actions}

        self.assertEqual(by_id["r-run"].action, ACTION_RUN)
        self.assertEqual(by_id["r-throttle"].action, ACTION_THROTTLE)
        self.assertEqual(by_id["r-thermal"].action, ACTION_CURTAIL_THERMAL)
        self.assertEqual(by_id["r-econ"].action, ACTION_CURTAIL_ECONOMIC)
        self.assertEqual(by_id["r-degraded"].action, ACTION_ALERT_DEGRADED)
        self.assertEqual(by_id["r-offline"].action, ACTION_ALERT_DEGRADED)

    def test_10_hysteresis_prevents_economic_flapping(self) -> None:
        snap = DEFAULT_FALLBACK_SNAPSHOT
        rig = self._make_rig(
            rig_id="r-hyst",
            hashrate_ths=104.0,
            nominal_ths=104.0,
            power_watts=3068.0,
        )
        econ = compute_rig_economics(104.0, 3068.0, snap, power_usd_kwh=0.08, pool_fee_pct=1.0, stale_pct=rig.stale_pct)
        be = econ.breakeven_usd_kwh  # ~0.077

        engine = CurtailmentEngine()
        # Step 1: power above break-even -> CURTAIL_ECONOMIC
        act1 = engine.evaluate_rig(rig, snap, CurtailmentPolicy(power_usd_kwh=be + 0.002, hysteresis_usd_kwh=0.005))
        self.assertEqual(act1.action, ACTION_CURTAIL_ECONOMIC)

        # Step 2: power drops slightly below break-even (within hysteresis band) -> stays CURTAIL_ECONOMIC
        act2 = engine.evaluate_rig(rig, snap, CurtailmentPolicy(power_usd_kwh=be - 0.002, hysteresis_usd_kwh=0.005))
        self.assertEqual(act2.action, ACTION_CURTAIL_ECONOMIC)
        self.assertTrue(any("hysteresis_hold" in r for r in act2.reasons))

        # Step 3: power drops beyond hysteresis band -> resumes RUN
        act3 = engine.evaluate_rig(rig, snap, CurtailmentPolicy(power_usd_kwh=be - 0.006, hysteresis_usd_kwh=0.005))
        self.assertEqual(act3.action, ACTION_RUN)

    def test_11_fleet_savings_calculation(self) -> None:
        snap = DEFAULT_FALLBACK_SNAPSHOT
        policy = CurtailmentPolicy(power_usd_kwh=0.12)
        rigs = [
            self._make_rig(rig_id="r-s21pro", hashrate_ths=234.0, nominal_ths=234.0, power_watts=3510.0),
            self._make_rig(rig_id="r-s19j", hashrate_ths=104.0, nominal_ths=104.0, power_watts=3068.0),
        ]
        ev = CurtailmentEngine().evaluate_fleet(rigs, snap, policy)
        s = ev.summary
        self.assertEqual(s.total_rigs, 2)
        self.assertEqual(s.online_rigs, 2)
        self.assertAlmostEqual(s.total_ths, 338.0, places=2)
        self.assertAlmostEqual(s.active_ths, 234.0, places=2)
        self.assertAlmostEqual(s.curtailed_watts, 3068.0, places=2)
        self.assertGreater(s.daily_savings_usd, 0.0)
        self.assertAlmostEqual(s.optimized_net_usd_day - s.baseline_net_usd_day, s.daily_savings_usd, places=4)

    def test_12_protect_gate_live_actuation_guard(self) -> None:
        snap = DEFAULT_FALLBACK_SNAPSHOT
        policy = CurtailmentPolicy(power_usd_kwh=0.12)
        rig = self._make_rig(rig_id="r-s19j", hashrate_ths=104.0, nominal_ths=104.0, power_watts=3068.0)
        ev = CurtailmentEngine().evaluate_fleet([rig], snap, policy)
        rigs_by_id = {rig.rig_id: rig}

        executed_calls: list[str] = []

        def _fake_exec(r: RigTelemetry, a) -> str:
            executed_calls.append(f"{r.rig_id}:{a.action}")
            return "slept"

        # 1. Dry-run by default: never executes
        dry_res = apply_curtailment_actions(ev.actions, rigs_by_id, dry_run=True, executor=_fake_exec)
        self.assertEqual(len(dry_res), 1)
        self.assertTrue(dry_res[0].dry_run)
        self.assertFalse(dry_res[0].executed)
        self.assertEqual(executed_calls, [])

        # 2. Live actuation first attempt -> ProtectGate warns once and blocks
        gate = ProtectGate()
        warn_res = apply_curtailment_actions(
            ev.actions, rigs_by_id, protect_gate=gate, dry_run=False, executor=_fake_exec
        )
        self.assertEqual(warn_res[0].protect_status, "warn_once")
        self.assertFalse(warn_res[0].executed)
        self.assertIsNotNone(warn_res[0].danger_key)
        self.assertIn("Heads up", warn_res[0].warning_message)
        self.assertEqual(executed_calls, [])

        # 3. Operator approves with eyes open -> executes without nagging
        assert warn_res[0].danger_key is not None
        gate.record_informed_decision(warn_res[0].danger_key, proceed=True, note="operator approved")
        ok_res = apply_curtailment_actions(
            ev.actions, rigs_by_id, protect_gate=gate, dry_run=False, executor=_fake_exec
        )
        self.assertEqual(ok_res[0].protect_status, "approved_by_user")
        self.assertTrue(ok_res[0].executed)
        self.assertEqual(executed_calls, ["r-s19j:CURTAIL_ECONOMIC"])

        # 4. Operator declines -> stays blocked
        gate.record_informed_decision(warn_res[0].danger_key, proceed=False, note="hold off")
        blocked_res = apply_curtailment_actions(
            ev.actions, rigs_by_id, protect_gate=gate, dry_run=False, executor=_fake_exec
        )
        self.assertEqual(blocked_res[0].protect_status, "blocked_by_user")
        self.assertFalse(blocked_res[0].executed)
        self.assertEqual(len(executed_calls), 1)

    def test_13_cli_smoke_both_entrypoints(self) -> None:
        buf_json = io.StringIO()
        with contextlib.redirect_stdout(buf_json):
            rc = aira_cli_main(["miner-ops", "--power-kwh", "0.08", "--simulate", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf_json.getvalue())
        self.assertEqual(data["summary"]["total_rigs"], 6)
        self.assertEqual(len(data["actions"]), 6)
        self.assertIn("hashprice", data)

        buf_human = io.StringIO()
        with contextlib.redirect_stdout(buf_human):
            rc2 = miner_ops_cli_main(["--power-kwh", "0.08", "--simulate"])
        self.assertEqual(rc2, 0)
        out = buf_human.getvalue()
        self.assertIn("Aira Miner Ops", out)
        self.assertIn("CURTAIL_THERMAL", out)
        self.assertIn("CURTAIL_ECONOMIC", out)
        self.assertIn("ALERT_DEGRADED", out)


if __name__ == "__main__":
    unittest.main()
