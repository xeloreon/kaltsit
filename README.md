# Kaltsit AI Agent

A voice assistant with a Kaltsit persona: microphone → speech-to-text → LLM →
text-to-speech → speaker.

```
mic ──► VAD ──► stt engine ──► brain (Gemma / Claude / OpenRouter) ──► tts engine ──► speaker
```

Both engines ship as ElevenLabs adapters over the official SDK: TTS streams PCM
per sentence, STT uploads one WAV per utterance to Scribe. Both are registries,
so nothing else in the code learns which provider you picked — swap one with two
lines (see "Bring your own speech engine" below).

## Setup

The core install is deliberately light — no torch, no model weights. It is enough
for `kaltsit --text` with the default gemma provider.

| Goal | Command |
|---|---|
| Text/LLM only (gemma) | `uv sync` |
| + ElevenLabs TTS | `uv sync --extra elevenlabs` |
| + dev tools | `uv sync --extra dev` |
| + web search (Keenable) | `uv sync --extra web` |
| + Discord bot / voice | `uv sync --extra discord` |
| Claude brain | `uv pip install anthropic` |
| OpenRouter brain | `uv pip install openrouter` |

There is no `all` extra on purpose — combine the ones you need (pip:
`-e ".[dev]"`). The Claude and OpenRouter SDKs are not declared at all; install
only the one you use.

```bash
uv sync --extra dev
uv run kaltsit --text "hi"
```

Without uv:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

You need a microphone and speakers for the voice loop, and a GPU for reasonable
latency if your speech engine runs locally.

## Run

```bash
uv run kaltsit            # console: Discord bot + /chat, /call, /memory, ...
uv run kaltsit --once -v  # one voice turn, verbose
uv run kaltsit --text "hi"  # text-only: no mic, no TTS
```

Or via make (`make` picks `.venv` automatically once it exists):

```bash
make run                 # console: Discord bot + terminal commands
python -m kaltsit --help
```

`make run` starts everything in one process: the Discord bot in the background (if
`DISCORD_TOKEN` is set) and a `kaltsit>` prompt in the terminal. All of it shares
one Kal'tsit and one memory; turns run one at a time.

```
/chat     typed chat with Kal'tsit (Ctrl+C to come back)
/call     voice call on this device: mic in, speakers out (Ctrl+C to hang up)
/memory   memory size: turns, chars, summary, archive
/config   the effective configuration, secrets masked
/help     the list
/quit     stop everything, Discord bot included
```

`kaltsit --text "..."` constructs only the LLM client, so it's the fastest way to
check a provider without loading any speech model.

## Web search

Opt-in via `WEB_SEARCH=true`. It adds two tools to the same loop the memory tools
use — `web_search(query)` and `web_fetch(url, prompt)` — backed by
[Keenable](https://keenable.ai) (`uv sync --extra web`). Keyless works; put a free
`KEENABLE_API_KEY` in `.env` for your own rate limit (100k requests/month) and a
larger fetch batch.

The web tools ride on the same `BRAIN_TOOLS` switch as the memory tools: with
`BRAIN_TOOLS=off` they are not offered, and a warning is logged if `WEB_SEARCH=true`
is set alongside it.

## Discord

Text chat only for now — the voice channel is a separate job.

1. Create an application at https://discord.com/developers/applications, add a bot,
   and copy its token into `.env` as `DISCORD_TOKEN`.
2. Enable **Message Content Intent** under Bot → Privileged Gateway Intents; the bot
   reads nothing without it.
3. Invite it with the `bot` scope (and `applications.commands` if you add any).
4. Optional: `DISCORD_CHANNEL_ID` limits it to one guild channel; without it the bot
   only answers DMs. `DISCORD_ALLOWED_USERS` is a comma-separated id allowlist.

```bash
make sync                 # installs py-cord with the other extras
make run                  # bot in the background; or `kaltsit --discord` for the bot alone
```

It shares the same memory, persona and `source="chat"` style as `--text`, so a
Discord conversation continues the one Kal'tsit already has.

### Voice call

Ask her to join ("join the call", by text or voice) and she joins the voice channel
you are in — or `DISCORD_VOICE_CHANNEL_ID` if you are not in one. Ask her to leave
and she leaves. Join and leave are model tools (`join_voice` / `leave_voice`), so
they need `BRAIN_TOOLS=auto` or `always`; she never joins on her own.

In the call she hears each speaker, cuts their speech at `SILENCE_DURATION` of
quiet, and answers through STT → brain (voice style) → TTS. Text replies are also
spoken while she is in a call. `DISCORD_ALLOWED_USERS` limits who she listens to.

Voice runs on py-cord pinned to a `master` commit: the DAVE voice-receive fix is
merged there but not released on PyPI yet (2.8.0/2.8.1 crash when recording starts).

Voice needs `libopus` (Debian/Ubuntu: `apt install libopus0`) — it is loaded from
`libopus.so.0` automatically.

## Configuration

All settings come from the environment and `.env`; every key is listed and
documented in `.env.example`, generated from the `SETTINGS` table in
`src/kaltsit/config.py`, so the two can never drift.

Precedence, highest first:

```
process environment  >  .env  >  optional config.toml  >  defaults in config.py
```

```bash
cp .env.example .env      # every override, already documented
python -m kaltsit.config --write   # regenerate .env.example
kaltsit --print-config    # what is actually in effect (secrets masked)
kaltsit --memory-stats    # turns, message chars, summary chars, file + archive size
```

A `config.toml` is optional and **not** generated: point `KALTSIT_CONFIG` (or
`--config PATH`) at one if you prefer a file layer. Secrets (`BRAIN_API_KEY`,
`STT_API_KEY`, `TTS_API_KEY`) are env-only either way. Only the selected engine's
credential is required.

The most-touched keys:

| Key | Default | Notes |
|---|---|---|
| `brain.engine` | `gemma` | env `BRAIN_ENGINE` (alias `BRAIN_CLIENT`); `gemma` \| `claude` \| `openrouter` \| `opencode` |
| `brain.model` | empty | env `BRAIN_MODEL`; blank means the engine's own default |
| `brain.base_url` | empty | env `BRAIN_BASE_URL`; blank uses the engine's default (gemma ngrok tunnel, OpenCode Zen) |
| `brain.max_tokens` / `brain.timeout` | `1024` / `60.0` | env `BRAIN_MAX_TOKENS`, `BRAIN_TIMEOUT` |
| `brain.config_dir` | `config` | env `KALTSIT_CONFIG_DIR`; folder holding the editable prompts (`PERSONA.md`, later `TOOL_RULES.md`, `SUMMARY.md`) |
| `brain.tools` | `auto` | env `BRAIN_TOOLS`; `off` \| `auto` \| `always` — may the model query/save memory; `off` falls back to code-side keyword injection |
| `brain.tool_calls` | `3` | env `BRAIN_TOOL_CALLS`; hard cap on tool calls per turn |
| `brain.api_key` | env only | `BRAIN_API_KEY`; secret |
| `stt.engine` / `tts.engine` | `elevenlabs` | env `STT_ENGINE`, `TTS_ENGINE`; picks the registered adapter |
| `stt.model` | `scribe_v1` | env `STT_MODEL`; the transcription model |
| `tts.pipelined` | `true` | env `TTS_PIPELINED`; overlap synth with playback |
| `tts.voice_id` | empty | env `TTS_VOICE_ID`; the voice to speak with |
| `tts.model` | `eleven_multilingual_v2` | env `TTS_MODEL` |
| `stt.api_key` / `tts.api_key` | env only | `STT_API_KEY`, `TTS_API_KEY`; engine-agnostic, never in `config.toml` |
| `audio.silence_threshold` | `0.009` | env `SILENCE_THRESHOLD`, RMS gate |
| `audio.input_device` / `audio.output_device` | empty | env `AUDIO_INPUT_DEVICE`, `AUDIO_OUTPUT_DEVICE`; ALSA `hw:` name or index, empty = system default |
| `web.enabled` | `false` | env `WEB_SEARCH`; adds `web_search`/`web_fetch` to the model's tools |
| `web.api_key` | `""` | env `KEENABLE_API_KEY` (secret); optional — keyless works, a key raises the limits |
| `discord.channel_id` | `0` | env `DISCORD_CHANNEL_ID`; guild channel to answer in, `0` = DMs only |
| `discord.allowed_users` | `""` | env `DISCORD_ALLOWED_USERS`; comma-separated ids, empty = anyone in the right place |
| `discord.token` | `""` | env `DISCORD_TOKEN` (secret); required by `--discord` |
| `memory.keep_turns` | `8` | env `MEMORY_KEEP_TURNS`; recent turns kept verbatim in the prompt and in the active file |
| `memory.summary_at_chars` | `24000` | env `MEMORY_SUMMARY_AT_CHARS`; active file size that triggers folding the older turns into the summary |

`KALTSIT_CONFIG` (or `--config PATH`) selects a different config file.

## Tests

```bash
make test    # core deps only: no models, mic, network, or API keys
```

A slow, opt-in integration marker exists for whatever engine you add
(`KALTSIT_SLOW=1 pytest -m slow`); nothing uses it today.

## Layout

```
src/kaltsit/
├── cli.py          argument parsing + wiring (only file with if __name__)
├── pipeline.py     the turn loop; dependencies injected
├── config.py       the only reader of os.environ; SETTINGS table = all config
├── api/            transports: one call each, plain data out
│   └── gemma/ claude/ openrouter/     LLM requests
├── audio/          vad.py (pure state machine), capture, playback
├── stt/            engine registry (elevenlabs) + stream.py-free adapter
├── tts/            engine registry (elevenlabs) + stream.py (pure splitting)
└── brain/          base.py (Protocol), persona, memory, agent, providers
```

Adding an LLM provider = one `api/` transport + one class and one registry row in
`brain/providers.py`. Nothing else changes.

## Bring your own speech engine

Both registries hold one entry (`elevenlabs`). Any object satisfying the
pipeline's protocols works — no base class, no registration ceremony beyond two
lines:

```python
# stt:    transcribe(audio, sampling_rate=16000) -> str
# tts:    stream(text) -> Iterable[(audio, sample_rate)]
from kaltsit.stt import ENGINES as STT_ENGINES
from kaltsit.config import STT_ENGINES as STT_ENGINE_NAMES
from kaltsit.config import TTS_ENGINES as TTS_ENGINE_NAMES
from kaltsit.tts import ENGINES as TTS_ENGINES

STT_ENGINES["my_stt"] = MyStt          # + "my_stt" in STT_ENGINE_NAMES
TTS_ENGINES["my_tts"] = MyTts          # + "my_tts" in TTS_ENGINE_NAMES
```

`build_stt` / `build_tts` then construct the selected one from `config.stt` /
`config.tts`; nothing in `pipeline.py`, `cli.py` or the brain ever learns which
engine you picked. `kaltsit.tts.stream` gives you sentence splitting and the
cancellable producer thread for free.

## Requirements

- Python 3.12 (pinned in `.python-version`; 3.15 is blocked by onnxruntime wheels)
- A microphone and speakers
- GPU recommended (CUDA) for STT/TTS
- Optional: an LLM endpoint or API key for the provider you pick
