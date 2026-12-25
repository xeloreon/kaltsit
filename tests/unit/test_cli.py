"""CLI wiring: the local call fails with a clear error when audio is missing."""

from __future__ import annotations

import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from kaltsit import __version__
from kaltsit.cli import build_call_pipeline
from kaltsit.config import Config
from kaltsit.utils.errors import AudioError


class TestBuildPipeline(unittest.TestCase):
    def test_missing_audio_stack_is_an_audio_error(self):
        config = Config.from_env({}, load_env_file=False, load_config_file=False)
        # A None entry makes the import fail, like sounddevice without PortAudio;
        # drop the cached capture module so the import actually runs.
        modules = {"sounddevice": None, "kaltsit.local_gateway.capture": None}
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaises(AudioError) as ctx:
                build_call_pipeline(config, agent=None)
        self.assertIn("PortAudio", str(ctx.exception))


class TestVersion(unittest.TestCase):
    def test_version_comes_from_pyproject(self):
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        self.assertEqual(__version__, declared)


if __name__ == "__main__":
    unittest.main()
