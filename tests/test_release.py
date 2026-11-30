import json
import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import yaml

from deploy import broker, notify_failure, prepare_cache, release_gate

A = "a" * 40
B = "b" * 40
FAKE_TOKEN = "synthetic_header_fixture"
ROOT = Path(__file__).resolve().parents[1]
QUALIFIED = {"RELEASE_ENABLED": "1", "BROKER_SHA256": "1" * 64, "UNIT_SHA256": "2" * 64}
WORKFLOWS = ROOT / ".github/workflows"
PUBLIC_RUN_EXPRESSIONS = {
    "dependabot-auto-merge.yml": {"github.event.repository.default_branch", "github.workflow"},
}


def assert_public_run_expressions(source, jobs_by_name, allowed):
    for job, steps in jobs_by_name:
        for step in steps:
            for expression in re.findall(r"\$\{\{(.*?)\}\}", step.get("run", ""), flags=re.DOTALL):
                if expression.strip() not in allowed:
                    raise AssertionError(
                        f"{source}: {job}/{step.get('name', 'unnamed')} has an unapproved run expression"
                    )


class WorkflowCredentialTest(unittest.TestCase):
    def test_run_bodies_use_only_approved_public_expressions(self):
        for path in sorted(WORKFLOWS.glob("*.y*ml")):
            workflow = yaml.safe_load(path.read_text())
            jobs = ((name, job.get("steps", [])) for name, job in workflow["jobs"].items())
            assert_public_run_expressions(path.name, jobs, PUBLIC_RUN_EXPRESSIONS.get(path.name, set()))

        for path in sorted((ROOT / ".github/actions").rglob("action.y*ml")):
            action = yaml.safe_load(path.read_text())
            assert_public_run_expressions(path.name, [("action", action["runs"].get("steps", []))], set())

    def test_run_expression_guard_rejects_credential_interpolation_in_quality_step(self):
        workflow = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
        job = workflow["jobs"]["quality"]
        for expression in (
            "secrets.FIXTURE",
            "github['token']",
            "env.FIXTURE",
            "steps.fixture.outputs.value",
        ):
            with self.subTest(expression=expression), self.assertRaisesRegex(AssertionError, "quality/"):
                job["steps"][-1]["run"] = 'printf "%s" "${{ ' + expression + ' }}"'
                assert_public_run_expressions("ci.yml", [("quality", job["steps"])], set())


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
        workflow = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
        cases = (
            ("admit", "GITHUB_TOKEN", "release_credential", ["-m", "deploy.release_gate", "early"]),
            ("activation", "GITHUB_TOKEN", "release_credential", ["-m", "deploy.release_gate", "late"]),
            ("activation-failure", "OPSBOT_API_KEY", "notification_credential", ["-m", "deploy.notify_failure"]),
        )
        steps = {
            step.get("id"): step["run"] for job in workflow["jobs"].values() for step in job["steps"] if "run" in step
        }
        with tempfile.TemporaryDirectory() as tmp:
            for step_id, credential, scratch, module in cases:
                with self.subTest(step=step_id):
                    boundary = (
                        "#!/usr/bin/python3\nimport os, sys\n"
                        f"if {credential!r} in os.environ or {scratch!r} in os.environ "
                        f"or {FAKE_TOKEN!r} in os.environ.values():\n"
                        "    raise SystemExit('fixture credential reached an external process environment')\n"
                    )
                    helper = Path(tmp) / "python3"
                    helper.write_text(boundary + "import json\nprint(json.dumps([sys.argv[1:], sys.stdin.read()]))\n")
                    helper.chmod(0o700)
                    wrapper = Path(tmp) / "env"
                    wrapper.write_text(boundary + "os.execv('/usr/bin/env', ['env', *sys.argv[1:]])\n")
                    wrapper.chmod(0o700)
                    env = {
                        "PATH": f"{tmp}:{os.defpath}",
                        credential: FAKE_TOKEN,
                        scratch: FAKE_TOKEN,
                        "GITHUB_EVENT_NAME": "push",
                        "GITHUB_REF": release_gate.MAIN,
                        "GITHUB_SHA": A,
                        "RELEASE_SHA": A,
                    }
                    result = subprocess.run(
                        ["bash", "-aexc", steps[step_id]], env=env, capture_output=True, text=True, check=False
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    argv, data = json.loads(result.stdout)
                    suffix = ["push", release_gate.MAIN, A, A] if step_id != "activation-failure" else []
                    self.assertEqual(argv, [*module, *suffix])
                    self.assertNotIn(FAKE_TOKEN, result.stderr)
                    self.assertEqual(data, FAKE_TOKEN + "\n")

    def test_nonstandard_json_constants_in_unchecked_fields_fail_closed(self):
        valid = json.dumps({"ref": release_gate.MAIN, "object": {"type": "commit", "sha": A}})
        connection = Mock()
        with patch.object(release_gate.http.client, "HTTPSConnection", return_value=connection):
            for literal in ("NaN", "Infinity", "-Infinity"):
                with self.subTest(literal=literal):
                    raw = (valid[:-1] + ',"unused":' + literal + "}").encode()
                    connection.getresponse.return_value = Mock(status=200, read=Mock(return_value=raw))
                    with self.assertRaisesRegex(RuntimeError, "malformed"):
                        release_gate.live_tip(FAKE_TOKEN)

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


class ReleaseOperationsTest(unittest.TestCase):
    def test_cache_preflight_refuses_untrusted_script_and_parents_before_cache_work(self):
        script = Path("/usr/local/share/embedding-api/.prepare_cache.fixture")
        cases = (
            (script, 0, stat.S_IFREG | 0o666),
            (script, 1000, stat.S_IFREG | 0o600),
            (script.parent, 0, stat.S_IFDIR | 0o775),
            (script.parent, 1000, stat.S_IFDIR | 0o755),
            (script.parent, 0, stat.S_IFLNK | 0o777),
        )
        for unsafe_path, owner, mode in cases:

            def metadata(path, unsafe_path=unsafe_path, owner=owner, mode=mode):
                if path == unsafe_path:
                    return SimpleNamespace(st_uid=owner, st_mode=mode)
                kind = stat.S_IFREG if path == script else stat.S_IFDIR
                return SimpleNamespace(st_uid=0, st_mode=kind | 0o700)

            with (
                self.subTest(path=unsafe_path, owner=owner, mode=mode),
                patch.object(prepare_cache, "__file__", str(script)),
                patch.object(prepare_cache.os, "geteuid", return_value=0),
                patch.object(Path, "lstat", metadata),
                patch.object(prepare_cache.grp, "getgrnam", return_value=SimpleNamespace(gr_gid=123)) as group,
                patch.object(prepare_cache, "prepare_directory") as prepare,
                patch("builtins.print") as message,
            ):
                self.assertEqual(prepare_cache.main(), 1)
                self.assertIn(str(unsafe_path), message.call_args.args[0])
                group.assert_not_called()
                prepare.assert_not_called()

    def test_prepare_cache_creates_only_missing_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            prepare_cache.prepare_directory(cache, os.getuid(), os.getgid())
            self.assertEqual(stat.S_IMODE(cache.stat().st_mode), 0o750)
            with patch.object(prepare_cache.os, "chown") as chown, patch.object(Path, "chmod") as chmod:
                prepare_cache.prepare_directory(cache, os.getuid(), os.getgid())
                chown.assert_not_called()
                chmod.assert_not_called()

    def test_incompatible_and_symlink_caches_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            cache.chmod(0o755)
            alias = Path(tmp) / "alias"
            alias.symlink_to(cache, target_is_directory=True)
            for path in (cache, alias):
                with self.subTest(path=path), self.assertRaisesRegex(prepare_cache.Refusal, "Root qualification"):
                    prepare_cache.prepare_directory(path, os.getuid(), os.getgid())
                self.assertEqual(stat.S_IMODE(cache.stat().st_mode), 0o755)
            self.assertTrue(alias.is_symlink())

    def test_ops_bot_failure_event_is_bounded_and_never_follows_redirects(self):
        connection = Mock()
        with patch.object(notify_failure.http.client, "HTTPSConnection", return_value=connection) as tls:
            for status in (204, 302):
                with self.subTest(status=status):
                    connection.getresponse.return_value = Mock(status=status)
                    if status == 204:
                        notify_failure.notify(FAKE_TOKEN, "123")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "refused"):
                            notify_failure.notify(FAKE_TOKEN, "123")
        self.assertEqual(tls.call_args_list, [call("ops.arcanada.ai", timeout=10)] * 2)
        self.assertEqual(connection.request.call_count, 2)
        for request in connection.request.call_args_list:
            self.assertEqual(request.args, ("POST", "/events"))
            payload = json.loads(request.kwargs["body"])
            self.assertEqual(payload["category"], "fatal")
            self.assertEqual(payload["dedup_key"], "embedding-api-deploy-123")
            self.assertNotIn(FAKE_TOKEN, request.kwargs["body"])

    def test_workflow_keeps_production_fence_and_serializes_activation(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text()
        deploy_job = workflow.split("\n  deploy:\n", 1)[1]
        self.assertIn("group: deploy-embedding-api\n      queue: max\n      cancel-in-progress: false", deploy_job)
        self.assertIn("group: embedding-api-production", deploy_job)
        self.assertIn("labels: [self-hosted, Linux, arcana-prod, arcana-prd-embedding-deploy]", deploy_job)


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

    def test_cutover_rechecks_main_after_stop_before_touching_link_or_unit(self):
        cases = (
            ("push", B, None, broker.SUPERSEDED),
            ("workflow_dispatch", B, None, "ceased to be live main"),
            ("push", A, OSError("source unavailable"), "source unavailable"),
            ("workflow_dispatch", A, OSError("source unavailable"), "source unavailable"),
        )
        for event, after_stop, read_error, expected in cases:
            with (
                self.subTest(event=event, after_stop=after_stop, read_error=read_error),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                candidate, previous = root / A, root / B
                current, unit, template = root / "current", root / broker.UNIT.name, root / "template"
                candidate.mkdir()
                previous.mkdir()
                current.symlink_to(previous)
                unit.write_bytes(b"prior unit")
                unit.chmod(0o640)
                template.write_bytes(b"next unit")

                operations = Mock()
                operations.tip.side_effect = [A, A, read_error or after_stop]
                with (
                    patch.multiple(broker, ROOT=root, CURRENT=current, UNIT=unit, TEMPLATE=template),
                    patch.object(broker, "qualify_host"),
                    patch.object(broker, "host_lock"),
                    patch.object(broker, "source_tip", operations.tip),
                    patch.object(broker, "previous_release", return_value=(previous, B, b"prior unit", 0o640)),
                    patch.object(broker, "prepare_release", return_value=candidate),
                    patch.object(broker, "verify_service", operations.verify),
                    patch.object(broker, "systemctl", operations.service),
                    patch.object(broker, "switch_release", operations.switch),
                ):
                    if expected == broker.SUPERSEDED:
                        self.assertEqual(broker.deploy(event, A), expected)
                    else:
                        with self.assertRaisesRegex((broker.Refusal, OSError), expected):
                            broker.deploy(event, A)
                repository = operations.tip.call_args.args[0]
                self.assertEqual(
                    operations.mock_calls,
                    [
                        call.tip(repository),
                        call.verify(B),
                        call.tip(repository),
                        call.service("stop", unit.name),
                        call.tip(repository),
                        call.service("start", unit.name),
                        call.verify(B),
                    ],
                )
                self.assertEqual(current.resolve(), previous)
                self.assertEqual(unit.read_bytes(), b"prior unit")
                self.assertEqual(stat.S_IMODE(unit.stat().st_mode), 0o640)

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
                    patch.object(broker, "source_tip", return_value=B),
                    self.assertRaisesRegex(broker.Refusal, f"rollback verified at {A}"),
                ):
                    broker.restore_or_activate(
                        candidate, b"next unit", previous, A, b"prior unit", 0o640, repository=root, event="push"
                    )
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
            patch.object(broker, "source_tip", return_value=B),
            patch.object(broker, "switch_release"),
            patch.object(broker, "verify_service", side_effect=broker.Refusal("unhealthy")),
            self.assertRaisesRegex(broker.Refusal, "recovery could not be verified"),
        ):
            broker.restore_or_activate(
                Path(B), b"next unit", Path(A), A, b"prior unit", 0o644, repository=Path("/fixture"), event="push"
            )

    def test_failed_predecessor_restart_is_a_failure_even_for_stale_push(self):
        with (
            patch.object(broker, "systemctl"),
            patch.object(broker, "source_tip", return_value=B),
            patch.object(broker, "switch_release") as switch,
            patch.object(broker, "verify_service", side_effect=broker.Refusal("unhealthy")),
            self.assertRaisesRegex(broker.Refusal, "previous release could not be verified"),
        ):
            broker.restore_or_activate(
                Path(A), b"next unit", Path(B), B, b"prior unit", 0o644, repository=Path("/fixture"), event="push"
            )
        switch.assert_not_called()
