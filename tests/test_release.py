import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from deploy import broker, release_gate

A = "a" * 40
B = "b" * 40
FAKE_TOKEN = "synthetic_header_fixture"
ROOT = Path(__file__).resolve().parents[1]
QUALIFIED = {"RELEASE_ENABLED": "1", "BROKER_SHA256": "1" * 64, "UNIT_SHA256": "2" * 64}


class GateTest(unittest.TestCase):
    def test_each_push_freshness_guard_skips_without_authorization_or_activation(self):
        for stage in ("early", "late"):
            with (
                self.subTest(stage=stage),
                patch.dict(os.environ, QUALIFIED, clear=True),
                patch.object(release_gate, "live_tip", return_value=B),
                patch.object(release_gate, "qualify_runner"),
                patch.object(release_gate, "activate") as activate,
                patch.object(Path, "open") as authorize,
                patch("builtins.print") as notice,
            ):
                release_gate.run(stage, "push", release_gate.MAIN, A, A, FAKE_TOKEN)
                authorize.assert_not_called()
                activate.assert_not_called()
                self.assertIn("Superseded", notice.call_args.args[0])

    def test_selected_manual_revision_must_match_run_sha_main_ref_and_live_tip(self):
        with patch.object(release_gate, "live_tip", return_value=B):
            with self.assertRaisesRegex(RuntimeError, "Stale manual"):
                release_gate.run("early", "workflow_dispatch", release_gate.MAIN, A, A, FAKE_TOKEN)
            with self.assertRaisesRegex(RuntimeError, "exact full SHA"):
                release_gate.run("early", "workflow_dispatch", release_gate.MAIN, A, B, FAKE_TOKEN)
            with self.assertRaisesRegex(RuntimeError, "manual dispatch on main"):
                release_gate.run("early", "workflow_dispatch", "refs/heads/topic", A, A, FAKE_TOKEN)

    def test_early_gate_authorizes_only_qualified_and_fresh_release(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(release_gate, "live_tip", return_value=A):
            output = Path(tmp) / "github-output"
            with patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "Root must qualify"):
                    release_gate.run("early", "push", release_gate.MAIN, A, A, FAKE_TOKEN)
                self.assertFalse(output.exists())
            with patch.dict(os.environ, {**QUALIFIED, "GITHUB_OUTPUT": str(output)}, clear=True):
                release_gate.run("early", "push", release_gate.MAIN, A, A, FAKE_TOKEN)
                self.assertEqual(output.read_text(), f"revision={A}\n")

    def test_api_failure_and_ambiguous_json_abort(self):
        connection = Mock()
        with patch.object(release_gate.http.client, "HTTPSConnection", return_value=connection):
            for status, data in (
                (503, b""),
                (302, b""),
                (200, b"not JSON"),
                (200, b'{"object": {}, "object": {}}'),
                (200, b'{"ref":"refs/heads/other","object":{}}'),
            ):
                with self.subTest(status=status, data=data):
                    connection.getresponse.return_value = Mock(status=status, read=Mock(return_value=data))
                    with self.assertRaises(RuntimeError):
                        release_gate.live_tip(FAKE_TOKEN)
            # No redirect path can cause a second call to another host.
            self.assertEqual(connection.request.call_count, 5)
            paths = [args.args for args in connection.request.call_args_list]
            self.assertEqual(paths, [("GET", release_gate.REF_PATH)] * 5)

    def test_api_error_never_authorizes_or_invokes_broker(self):
        for stage in ("early", "late"):
            with (
                self.subTest(stage=stage),
                patch.dict(os.environ, QUALIFIED, clear=True),
                patch.object(release_gate, "live_tip", side_effect=RuntimeError("API failure")),
                patch.object(release_gate, "qualify_runner"),
                patch.object(release_gate, "activate") as activate,
                patch.object(Path, "open") as authorize,
            ):
                with self.assertRaisesRegex(RuntimeError, "API failure"):
                    release_gate.run(stage, "push", release_gate.MAIN, A, A, FAKE_TOKEN)
                authorize.assert_not_called()
                activate.assert_not_called()

    def test_credential_does_not_reach_broker_argv_or_stdin(self):
        connection = Mock()
        raw = json.dumps({"ref": release_gate.MAIN, "object": {"type": "commit", "sha": A}}).encode()
        connection.getresponse.return_value = Mock(status=200, read=Mock(return_value=raw))
        with (
            patch.dict(os.environ, QUALIFIED, clear=True),
            patch.object(release_gate.http.client, "HTTPSConnection", return_value=connection) as tls,
            patch.object(release_gate, "qualify_runner"),
            patch.object(release_gate.subprocess, "run", return_value=Mock(returncode=0)) as command,
        ):
            release_gate.run("late", "push", release_gate.MAIN, A, A, FAKE_TOKEN)
        tls.assert_called_once_with("api.github.com", timeout=15)
        self.assertEqual(connection.request.call_args.kwargs["headers"]["Authorization"], f"Bearer {FAKE_TOKEN}")
        self.assertEqual(command.call_args.args[0], ["/usr/bin/sudo", "-n", str(release_gate.BROKER)])
        self.assertEqual(command.call_args.kwargs["input"], f"push {A}\n")

    def test_workflow_shell_delivers_credential_only_on_stdin(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text().splitlines()
        starts = [i for i, line in enumerate(workflow) if "printf " in line and '"$GITHUB_TOKEN"' in line]
        self.assertEqual(len(starts), 2)
        with tempfile.TemporaryDirectory() as tmp:
            helper = Path(tmp) / "python3"
            helper.write_text(
                "#!/usr/bin/python3\nimport json, os, sys\n"
                "print(json.dumps([sys.argv[1:], os.getenv('GITHUB_TOKEN'), sys.stdin.read()]))\n"
            )
            helper.chmod(0o700)
            env = {
                **os.environ,
                "PATH": f"{tmp}:{os.environ['PATH']}",
                "GITHUB_TOKEN": FAKE_TOKEN,
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_REF": release_gate.MAIN,
                "GITHUB_SHA": A,
                "RELEASE_SHA": A,
            }
            for i in starts:
                script = "\n".join(line.strip() for line in workflow[i - 1 : i + 2])
                observed = json.loads(subprocess.check_output(["bash", "-ec", script], env=env))
                argv, inherited, data = observed
                self.assertNotIn(FAKE_TOKEN, argv)
                self.assertIsNone(inherited)
                self.assertEqual(data, FAKE_TOKEN + "\n")

    def test_wrong_runner_or_host_blocks_before_broker_and_api(self):
        for runner, host in (("different-runner", release_gate.HOST), (release_gate.RUNNER, "different-host")):
            with (
                self.subTest(runner=runner, host=host),
                patch.dict(os.environ, {**QUALIFIED, "RELEASE_RUNNER": runner}),
                patch.object(release_gate.socket, "gethostname", return_value=host),
                patch.object(release_gate, "live_tip") as api,
                patch.object(release_gate, "activate") as activate,
            ):
                with self.assertRaisesRegex(RuntimeError, "non-qualified runner or host"):
                    release_gate.run("late", "push", release_gate.MAIN, A, A, FAKE_TOKEN)
                api.assert_not_called()
                activate.assert_not_called()


class BrokerTest(unittest.TestCase):
    def test_contention_fails_closed_until_lock_is_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "release.lock"
            with (
                broker.host_lock(lock),
                self.assertRaisesRegex(broker.Refusal, "lock is held"),
                broker.host_lock(lock),
            ):
                self.fail("contending broker acquired active lock")
            with broker.host_lock(lock):
                self.assertTrue(lock.is_file())

    def test_host_freshness_before_staging_and_before_activation(self):
        for tips, should_stage in (([B], False), ([A, B], True)):
            with (
                self.subTest(tips=tips),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(broker, "ROOT", Path(tmp)),
                patch.object(broker, "qualify_host"),
                patch.object(broker, "host_lock"),
                patch.object(broker, "source_tip", side_effect=tips),
                patch.object(broker, "previous_release", return_value=(Path(tmp) / B, B, b"prior unit", 0o640)),
                patch.object(broker, "verify_service"),
                patch.object(broker, "prepare_release", return_value=Path(tmp) / A) as prepare,
                patch.object(broker, "restore_or_activate") as activate,
            ):
                (Path(tmp) / A).mkdir()
                self.assertEqual(broker.deploy("push", A), broker.SUPERSEDED)
                self.assertEqual(prepare.called, should_stage)
                activate.assert_not_called()

    def test_manual_refused_if_main_moves_under_host_lock(self):
        with patch.object(broker, "source_tip", return_value=B), self.assertRaisesRegex(broker.Refusal, "live main"):
            broker.matches_tip(Path("/unused-fixture"), "workflow_dispatch", A)

    def test_readiness_checks_model_and_both_embedding_vectors(self):
        health = {"status": "ok", "revision": A, "model": broker.MODEL, "dimension": 1024}
        item = {"index": 0, "dense": [0.25] * 1024, "sparse_weights": {"107": 0.5}}
        canary = {"model": broker.MODEL, "data": [item]}
        with patch.object(broker, "http_json", side_effect=[health, canary]) as http:
            broker.verify_service(A)
        self.assertEqual(http.call_args_list[0].args[0], "/health")
        self.assertEqual(http.call_args_list[1].args[0], "/v1/embeddings/dense-sparse")
        self.assertFalse(broker.canary_ok({**canary, "data": [{**item, "sparse_weights": {}}]}))
        self.assertFalse(broker.canary_ok({**canary, "data": [{**item, "dense": [float("nan")] * 1024}]}))
        with self.assertRaisesRegex(broker.Refusal, "expected ready embedding model"):
            broker.validate_health({**health, "dimension": 0}, A)

    def test_probe_requires_http_200_at_the_fixed_mesh_address(self):
        with (
            patch.object(broker.subprocess, "run", return_value=Mock(stdout=b"{}\n302")) as curl,
            self.assertRaises(OSError),
        ):
            broker.http_json("/health", 5)
        argv = curl.call_args.args[0]
        self.assertIn(f"http://{broker.ADDRESS}:{broker.PORT}/health", argv)
        self.assertNotIn("--location", argv)

    def test_wrong_or_missing_revision_restores_prior_unit_link_and_readiness(self):
        previous_health = {"status": "ok", "revision": A, "model": broker.MODEL, "dimension": 1024}
        canary = {"model": broker.MODEL, "data": [{"index": 0, "dense": [0.25] * 1024, "sparse_weights": {"3": 0.2}}]}
        for bad_health in ({"revision": A}, {}):
            with (
                self.subTest(bad_health=bad_health),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(broker, "systemctl") as service,
                patch.object(broker, "http_json", side_effect=[bad_health, previous_health, canary]),
            ):
                root = Path(tmp)
                previous, candidate = root / A, root / B
                current, unit = root / "current", root / broker.UNIT.name
                previous.mkdir()
                candidate.mkdir()
                current.symlink_to(previous)
                unit.write_bytes(b"prior unit")
                unit.chmod(0o640)
                with (
                    patch.multiple(broker, ROOT=root, CURRENT=current, UNIT=unit),
                    self.assertRaisesRegex(broker.Refusal, f"rollback verified at {A}"),
                ):
                    broker.restore_or_activate(candidate, b"next unit", previous, A, b"prior unit", 0o640)
                self.assertEqual(current.resolve(), previous)
                self.assertEqual(unit.read_bytes(), b"prior unit")
                self.assertEqual(unit.stat().st_mode & 0o777, 0o640)
                self.assertEqual(
                    service.call_args_list,
                    [call("stop", unit.name), call("daemon-reload"), call("start", unit.name)] * 2,
                )

    def test_rollback_health_failure_is_not_reported_as_recovery(self):
        with (
            patch.object(broker, "systemctl"),
            patch.object(broker, "switch_release"),
            patch.object(broker, "verify_service", side_effect=broker.Refusal("unhealthy")),
            self.assertRaisesRegex(broker.Refusal, "recovery could not be verified"),
        ):
            broker.restore_or_activate(Path(B), b"next unit", Path(A), A, b"prior unit", 0o644)
