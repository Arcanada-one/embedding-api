import argparse
import os
import runpy
import shlex
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HOST = "100.90.7.20"
PORT = 8300


class NetworkExposureTest(unittest.TestCase):
    def test_managed_service_binds_only_the_approved_mesh_endpoint(self):
        unit = (ROOT / "deploy/embedding-api.service").read_text()
        directives = unit.split("[Service]\n", 1)[1].split("\n[", 1)[0].splitlines()
        commands = [line.removeprefix("ExecStart=") for line in directives if line.startswith("ExecStart=")]
        self.assertEqual(len(commands), 1)
        argv = shlex.split(commands[0])
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("-b", "--bind", action="append")
        parsed, _ = parser.parse_known_args(argv[1:])
        self.assertEqual(parsed.bind, [f"{HOST}:{PORT}"])
        self.assertFalse(any("GUNICORN_CMD_ARGS" in line or line.startswith("EnvironmentFile=") for line in directives))
        settings = [
            line
            for line in directives
            if line.startswith(("Environment=EMBEDDING_HOST=", "Environment=EMBEDDING_PORT="))
        ]
        self.assertCountEqual(settings, [f"Environment=EMBEDDING_HOST={HOST}", f"Environment=EMBEDDING_PORT={PORT}"])
        with patch.dict(os.environ, {}, clear=True):
            config = runpy.run_path(str(ROOT / "config.py"))
        self.assertEqual((config["BIND_HOST"], config["BIND_PORT"]), (HOST, PORT))
