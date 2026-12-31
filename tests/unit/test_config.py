"""Configuration: SETTINGS registry, TOML file, env precedence, validation."""

from __future__ import annotations

import dataclasses
import json
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kaltsit.brain import prompts
from kaltsit.config import (
    BRAIN_ENGINES,
    CONFIG_HOME,
    CONFIG_PATH_ENV,
    DATA_HOME,
    DATA_SECTIONS,
    SECTIONS,
    SETTINGS,
    AudioConfig,
    BrainConfig,
    Config,
    MemoryConfig,
    SttConfig,
    TtsConfig,
    default_config,
    describe,
    ensure_config_home,
    load_dotenv,
    render_env_example,
    render_toml,
    render_user_env,
)
from kaltsit.utils.errors import ConfigError


#: Hermetic: no process env, no .env, no config.toml.
def make(env, **kwargs):
    return Config.from_env(env, load_env_file=False, load_config_file=False, **kwargs)


class TestDefaults(unittest.TestCase):
    def test_defaults(self):
        config = default_config()
        self.assertEqual(config.brain.engine, "gemma")
        self.assertEqual(config.brain.model, "")
        self.assertEqual(config.brain.api_key, "")
        self.assertEqual(config.audio.sample_rate, 16000)
        self.assertEqual(config.audio.channels, 1)
        self.assertEqual(config.memory.keep_turns, 8)
        # Both slots default to the bundled ElevenLabs adapter.
        self.assertEqual(config.stt.engine, "elevenlabs")
        self.assertEqual(config.stt.model, "scribe_v1")
        self.assertEqual(config.tts.engine, "elevenlabs")
        self.assertEqual(config.tts.model, "eleven_multilingual_v2")
        self.assertEqual(config.tts.voice_id, "")
        self.assertEqual(config.tts.api_key, "")
        self.assertEqual(config.stt.api_key, "")
        self.assertTrue(config.tts.pipelined)
        self.assertEqual(config.log_level, "INFO")

    def test_whitespace_env_is_treated_as_unset(self):
        self.assertEqual(make({"SAMPLE_RATE": "   "}).audio.sample_rate, 16000)

    def test_empty_secret_is_allowed(self):
        self.assertEqual(make({"BRAIN_API_KEY": ""}).brain.api_key, "")


class TestOverrides(unittest.TestCase):
    def test_engine_is_normalized(self):
        self.assertEqual(make({"BRAIN_ENGINE": " CLAUDE "}).brain.engine, "claude")

    def test_audio_tunables(self):
        config = make(
            {
                "SAMPLE_RATE": "48000",
                "SILENCE_THRESHOLD": "0.02",
                "IDLE_TIMEOUT": "5",
                "MIN_SPEECH_DURATION": "0.3",
            }
        )
        self.assertEqual(config.audio.sample_rate, 48000)
        self.assertAlmostEqual(config.audio.silence_threshold, 0.02)
        self.assertAlmostEqual(config.audio.idle_timeout, 5.0)
        self.assertAlmostEqual(config.audio.min_speech_duration, 0.3)

    def test_relative_path_resolves_against_the_config_folder(self):
        self.assertEqual(make({"DATA_DIR": "assets/tmp"}).data_dir, CONFIG_HOME / "assets" / "tmp")

    def test_config_and_data_live_in_the_ubuntu_user_folders(self):
        config = make({})
        self.assertEqual(config.config_dir, Path.home() / ".config" / "kaltsit")
        self.assertEqual(config.data_dir, Path.home() / ".local" / "share" / "kaltsit")
        self.assertEqual(DATA_HOME, config.data_dir)

    def test_absolute_path_is_kept(self):
        self.assertEqual(make({"DATA_DIR": "/tmp/x"}).data_dir, Path("/tmp/x"))

    def test_brain_api_key_is_read(self):
        self.assertEqual(make({"BRAIN_API_KEY": "k1"}).brain.api_key, "k1")


class TestValidation(unittest.TestCase):
    def test_unknown_engine_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            make({"BRAIN_ENGINE": "gpt5"})
        self.assertIn("gpt5", str(ctx.exception))

    def test_reasoning_level_is_checked(self):
        self.assertEqual(make({}).brain.reasoning, "default")
        self.assertEqual(make({"BRAIN_REASONING": "None"}).brain.reasoning, "none")
        with self.assertRaises(ConfigError) as ctx:
            make({"BRAIN_REASONING": "extreme"})
        self.assertIn("BRAIN_REASONING", str(ctx.exception))

    def test_files_roots_default_to_home(self):
        self.assertEqual(make({}).files.root_paths(), [Path.home()])
        roots = make({"FILES_ROOTS": "~/a, /tmp/b"}).files.root_paths()
        self.assertEqual(roots, [Path.home() / "a", Path("/tmp/b")])
        self.assertEqual(make({"FILES_ROOTS": ""}).files.root_paths(), [Path.home()])

    def test_timezone_defaults_to_empty_and_can_be_set(self):
        self.assertEqual(make({}).timezone, "")
        self.assertEqual(make({"TIMEZONE": "Asia/Jakarta"}).timezone, "Asia/Jakarta")

    def test_command_approval_is_checked(self):
        self.assertEqual(make({}).command.approval, "ask")
        self.assertEqual(make({"COMMAND_APPROVAL": "AUTO"}).command.approval, "auto")
        with self.assertRaises(ConfigError) as ctx:
            make({"COMMAND_APPROVAL": "off"})  # the tool can no longer be switched off
        self.assertIn("COMMAND_APPROVAL", str(ctx.exception))

    def test_bad_int_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            make({"SAMPLE_RATE": "fast"})
        self.assertIn("SAMPLE_RATE", str(ctx.exception))

    def test_bad_bool_rejected(self):
        with self.assertRaises(ConfigError):
            make({"TTS_PIPELINED": "maybe"})

    def test_bad_float_rejected(self):
        with self.assertRaises(ConfigError):
            make({"SILENCE_THRESHOLD": "loud"})

    def test_error_names_env_key_and_config_key(self):
        with self.assertRaises(ConfigError) as ctx:
            make({"CHANNELS": "many"})
        message = str(ctx.exception)
        self.assertIn("CHANNELS", message)
        self.assertIn("audio.channels", message)


class TestDotenv(unittest.TestCase):
    def test_parses_and_strips_quotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                '# comment\nBRAIN_ENGINE=claude\nBRAIN_API_KEY="secret"\n'
                "BRAIN_MODEL='x/y'\n\nBROKEN_LINE\n",
                encoding="utf-8",
            )
            env: dict[str, str] = {}
            load_dotenv(path, env)
        self.assertEqual(env["BRAIN_ENGINE"], "claude")
        self.assertEqual(env["BRAIN_API_KEY"], "secret")
        self.assertEqual(env["BRAIN_MODEL"], "x/y")
        self.assertNotIn("BROKEN_LINE", env)

    def test_does_not_override_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("A=fromfile\n", encoding="utf-8")
            env = {"A": "fromprocess"}
            load_dotenv(path, env)
        self.assertEqual(env["A"], "fromprocess")

    def test_missing_file_is_noop(self):
        env: dict[str, str] = {}
        load_dotenv(Path("/nonexistent/.env"), env)
        self.assertEqual(env, {})


class TestTomlFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "config.toml"

    def tearDown(self):
        self._tmp.cleanup()

    def load(self, text, env=None):
        self.path.write_text(text, encoding="utf-8")
        return Config.from_env(
            env or {},
            load_env_file=False,
            load_config_file=True,
            config_path=self.path,
        )

    def test_file_overrides_defaults(self):
        config = self.load("[audio]\nsample_rate = 48000\n")
        self.assertEqual(config.audio.sample_rate, 48000)

    def test_env_beats_file(self):
        self.path.write_text("[audio]\nsample_rate = 48000\n", encoding="utf-8")
        config = Config.from_env(
            {"SAMPLE_RATE": "22050"},
            load_env_file=False,
            load_config_file=True,
            config_path=self.path,
        )
        self.assertEqual(config.audio.sample_rate, 22050)

    def test_regenerating_file_round_trips_defaults(self):
        config = self.load(render_toml())
        self.assertEqual(config, default_config())

    def test_missing_file_uses_defaults(self):
        config = Config.from_env(
            {}, load_env_file=False, load_config_file=True, config_path=self.dir / "nope.toml"
        )
        self.assertEqual(config, default_config())

    def test_relative_path_resolves_to_the_config_folder(self):
        config = self.load('[general]\ndata_dir = "assets/x"\n')
        self.assertEqual(config.data_dir, CONFIG_HOME / "assets" / "x")

    def test_unknown_section_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load("[nope]\nx = 1\n")
        self.assertIn("unknown section", str(ctx.exception))

    def test_unknown_key_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load("[audio]\nnope = 1\n")
        self.assertIn("unknown key", str(ctx.exception))

    def test_invalid_toml_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load("[audio\n")
        self.assertIn("not valid TOML", str(ctx.exception))

    def test_secret_in_file_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load('[brain]\napi_key = "sk-secret"\n')
        self.assertIn("BRAIN_API_KEY", str(ctx.exception))

    def test_empty_secret_in_file_is_allowed(self):
        config = self.load('[brain]\napi_key = ""\n')
        self.assertEqual(config.brain.api_key, "")

    def test_config_path_env_var(self):
        self.path.write_text("[audio]\nsample_rate = 8000\n", encoding="utf-8")
        config = Config.from_env(
            {CONFIG_PATH_ENV: str(self.path)},
            load_env_file=False,
            load_config_file=True,
        )
        self.assertEqual(config.audio.sample_rate, 8000)


class TestRegistry(unittest.TestCase):
    def test_sections_are_valid(self):
        for setting in SETTINGS:
            self.assertIn(setting.section, SECTIONS)

    def test_kinds_are_valid(self):
        allowed = {"str", "int", "float", "bool", "path"}
        for setting in SETTINGS:
            self.assertIn(setting.kind, allowed, setting.key)

    def test_env_names_are_unique(self):
        names = [setting.env for setting in SETTINGS]
        self.assertEqual(len(names), len(set(names)))

    def test_keys_unique_within_section(self):
        pairs = [(s.section, s.key) for s in SETTINGS]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_defaults_match_kind(self):
        for setting in SETTINGS:
            if setting.kind == "int":
                self.assertIsInstance(setting.default, int, setting.key)
            elif setting.kind == "float":
                self.assertIsInstance(setting.default, float, setting.key)
            elif setting.kind == "bool":
                self.assertIsInstance(setting.default, bool, setting.key)
            elif setting.kind == "path":
                self.assertIsInstance(setting.default, Path, setting.key)
            else:
                self.assertIsInstance(setting.default, str, setting.key)

    def test_every_dataclass_field_is_configured(self):
        classes = {
            "audio": AudioConfig,
            "stt": SttConfig,
            "tts": TtsConfig,
            "memory": MemoryConfig,
            "brain": BrainConfig,
        }
        for section, cls in classes.items():
            configured = {s.key for s in SETTINGS if s.section == section}
            declared = {f.name for f in dataclasses.fields(cls)}
            self.assertEqual(configured, declared, section)

    def test_general_fields_are_configured(self):
        declared = {"log_level", "data_dir", "timezone"}
        configured = {s.key for s in SETTINGS if s.section == "general"}
        self.assertEqual(configured, declared)

    def test_secrets_are_env_only_keys(self):
        for setting in SETTINGS:
            if setting.secret:
                self.assertIn(setting.section, {"brain", "stt", "tts", "discord", "web"})
                self.assertTrue(setting.env.endswith(("_API_KEY", "_TOKEN")))

    def test_data_sections_match_brain_engines(self):
        self.assertEqual(tuple(BRAIN_ENGINES), ("gemma", "claude", "openrouter", "opencode"))
        self.assertIn("brain", DATA_SECTIONS)


class TestConfigFolder(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp()) / "kaltsit"
        patcher = mock.patch("kaltsit.config.CONFIG_HOME", self.home)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_first_run_writes_a_private_template_env(self):
        self.assertIn(self.home / ".env", ensure_config_home())
        env = self.home / ".env"
        self.assertEqual(env.read_text(encoding="utf-8"), render_user_env())
        self.assertEqual(stat.S_IMODE(env.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.home.stat().st_mode), 0o700)

    def test_first_run_copies_the_default_persona_and_memory(self):
        created = ensure_config_home()
        for name in ("PERSONA", "MEMORY"):
            path = self.home / f"{name}.md"
            self.assertIn(path, created)
            self.assertEqual(path.read_text(encoding="utf-8").strip(), prompts.packaged(name))
        loaded = prompts.PromptSet(self.home)
        self.assertEqual(loaded.sources["PERSONA"], str(self.home / "PERSONA.md"))

    def test_first_run_writes_default_attachment_limits(self):
        from kaltsit.brain.attachment_limits import DEFAULTS

        created = ensure_config_home()
        path = self.home / "attachments.json"
        self.assertIn(path, created)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), DEFAULTS)

    def test_existing_files_are_left_alone_and_missing_ones_added(self):
        self.home.mkdir(parents=True)
        (self.home / ".env").write_text("BRAIN_ENGINE=opencode\n")
        (self.home / "PERSONA.md").write_text("my own persona\n")
        self.assertEqual(
            ensure_config_home(), [self.home / "MEMORY.md", self.home / "attachments.json"]
        )
        self.assertEqual((self.home / ".env").read_text(), "BRAIN_ENGINE=opencode\n")
        self.assertEqual((self.home / "PERSONA.md").read_text(), "my own persona\n")
        self.assertEqual(ensure_config_home(), [])

    def test_env_is_read_from_the_config_folder(self):
        self.home.mkdir(parents=True)
        (self.home / ".env").write_text("BRAIN_ENGINE=opencode\n")
        config = Config.from_env({}, load_config_file=False)
        self.assertEqual(config.brain.engine, "opencode")
        self.assertEqual(config.config_dir, self.home)


class TestGeneratedFiles(unittest.TestCase):
    def test_committed_env_example_is_up_to_date(self):
        path = Path(".env.example")
        self.assertTrue(
            path.is_file(), "run `python -m kaltsit.config --write` to generate .env.example"
        )
        self.assertEqual(
            path.read_text(encoding="utf-8"),
            render_env_example(),
            "run `python -m kaltsit.config --write`",
        )

    def test_render_lists_every_non_secret_env_key(self):
        rendered = render_toml()
        for setting in SETTINGS:
            if setting.secret:
                self.assertNotIn(f"{setting.key} =", rendered)
            else:
                self.assertIn(f"# env: {setting.env}", rendered)

    def test_env_example_lists_every_key(self):
        rendered = render_env_example()
        for setting in SETTINGS:
            self.assertIn(f"{setting.env}=", rendered)

    def test_user_env_lists_only_the_template_keys(self):
        rendered = render_user_env()
        for setting in SETTINGS:
            if setting.in_template:
                self.assertIn(f"{setting.env}=", rendered)
            else:
                self.assertNotIn(f"{setting.env}=", rendered)

    def test_log_level_is_left_out_of_the_user_env_but_still_read(self):
        self.assertIn("LOG_LEVEL=INFO", render_env_example())
        self.assertNotIn("LOG_LEVEL=", render_user_env())
        self.assertEqual(make({"LOG_LEVEL": "DEBUG"}).log_level, "DEBUG")

    def test_describe_masks_secrets(self):
        config = make({"BRAIN_API_KEY": "sk-real", "BRAIN_ENGINE": "claude"})
        described = describe(config)
        self.assertNotIn("sk-real", described)
        self.assertIn('api_key = "***"', described)
        self.assertIn('engine = "claude"', described)


if __name__ == "__main__":
    unittest.main()
