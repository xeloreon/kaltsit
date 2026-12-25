# Kaltsit AI Agent

An assistant with a Kaltsit persona that you can talk to by text or voice: in the
terminal, on your own mic and speakers, and in Discord (text channels and a voice
call). All of it is one Kal'tsit with one memory.

```
mic / Discord ──► stt engine ──► brain (BRAIN_ENGINE) + tools ──► tts engine ──► speaker / Discord
```

The brain is any of `opencode`, `gemma`, `claude` or `openrouter`. Speech goes
through ElevenLabs adapters over the official SDK: TTS streams PCM per sentence,
STT uploads one WAV per utterance to Scribe. Both speech engines are registries, so
nothing else in the code learns which provider you picked (see "Bring your own
speech engine" below).

## Setup

```bash
make sync                       # every extra: elevenlabs, discord, web, dev
make run                        # the console
```

`make sync` runs `uv sync` with all extras. Plain `uv sync --extra X` **removes the
extras you leave out**, so prefer `make sync`. For reference, the extras are:

| Extra | Adds |
|---|---|
| `elevenlabs` | ElevenLabs TTS and STT (Scribe) |
| `discord` | the Discord bot and voice call (py-cord) |
| `web` | web search / fetch (Keenable) |
| `dev` | ruff, pyright, pyinstaller |

The Claude and OpenRouter SDKs are not declared at all; install only the one you
use (`uv pip install anthropic` / `uv pip install openrouter`).

Without uv:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[elevenlabs,discord,web,dev]"
```

## Run

```bash
make run                                # the console (same as `kaltsit`)
uv run kaltsit gateway discord start    # the Discord bot, in the background
uv run kaltsit gateway                  # which gateways are running
uv run kaltsit gateway discord stop
uv run kaltsit logs -f                  # follow the log live (no -f: last 100 lines)
uv run kaltsit -h                       # every command and flag
```

`kaltsit` opens a `kaltsit>` prompt in the terminal. The Discord bot is a separate
background process, started and stopped with `kaltsit gateway discord start|stop`
(its pid file lives in `~/.local/state/kaltsit/`). Both share one memory: a file
lock beside the turn file makes their turns run one at a time, and each turn
reloads the recent history, so what you typed shows up in her Discord context.

```
/chat     typed chat with Kal'tsit (Ctrl+C to come back)
/call     voice call on this device: mic in, speakers out (Ctrl+C to hang up)
/memory   memory size: turns, chars, summary, archive
/config   the effective configuration, secrets masked
/help     the list
/quit     close the console (also /exit, or Ctrl+C at this prompt)
```

## Tools

The model gets tools whenever its engine can call them (`opencode` and `gemma`
today): memory (search/read/save facts and topics), web search, read-only file
tools, shell commands, and on Discord the voice call (join/leave). None of them can
be switched off. `claude` and `openrouter` cannot call tools yet, so they get none
and fall back to code-side keyword recall (a warning is logged at startup).
`BRAIN_TOOL_CALLS` caps tool calls per turn, and every turn with tools gets the
whole `TOOL_RULES.md`.

### Web search

`web_search(query)` and `web_fetch(url, prompt)`, backed by
[Keenable](https://keenable.ai). Keyless works;
put a free `KEENABLE_API_KEY` in `.env` for your own rate limit (100k
requests/month) and a larger fetch batch.

### Files

`list_files(path)`, `read_file(path, start_line)` and `search_files(query, path)`
read without asking, inside `FILES_ROOTS` (comma-separated, default `~`). Paths
are resolved first, so a symlink cannot lead outside, and hidden files and folders (`.ssh`, `.env`, `.config`, …) and key files (`*.pem`,
`id_rsa`, …) are refused everywhere. Reads come in ~6000-character pages; a search
stops at 30 hits or 10 s and skips binaries, files over 1 MB and `node_modules`.

### Shell commands

`run_command(command)` runs one bash command in your home folder and returns the
exit status and output (killed after `COMMAND_TIMEOUT` seconds, output clipped).
`COMMAND_APPROVAL` decides what happens first:

- `ask` (default): she asks, and only a yes runs it. In `/chat` you answer y/N in
  the terminal. On Discord she posts the command and waits for a typed **yes** from
  `COMMAND_APPROVER_ID`: text turns ask in the same channel (a DM from someone
  else asks the approver in a DM), voice turns and `/call` ask in a DM. No answer
  within 60 s is a no; with no one to ask (no bot, no approver id) it is refused.
- `auto`: runs without asking. Anyone she answers can then run anything as you.

## Discord

1. Create an application at https://discord.com/developers/applications, add a bot,
   and copy its token into `.env` as `DISCORD_TOKEN`.
2. Enable **Message Content Intent** under Bot → Privileged Gateway Intents; the bot
   reads nothing without it.
3. Invite it with the `bot` scope.
4. Optional: `DISCORD_CHANNEL_ID` limits it to one guild channel; without it the bot
   only answers DMs. `DISCORD_ALLOWED_USERS` is a comma-separated id allowlist.

Then `kaltsit gateway discord start`. Discord text uses the
`chat` reply style and the same memory as the terminal.

### Voice call

Ask her to join ("join the call", by text or voice) and she joins the voice channel
you are in, or `DISCORD_VOICE_CHANNEL_ID` if you are not in one. Ask her to leave
and she leaves. Join and leave are model tools (`join_voice` / `leave_voice`), so
they need a tool-capable brain engine; she never joins on her own.

In the call she hears each speaker, cuts their speech at `SILENCE_DURATION` of
quiet, and answers through STT → brain (voice style) → TTS. Text replies are also
spoken while she is in a call. `DISCORD_ALLOWED_USERS` limits who she listens to.

Voice runs on py-cord pinned to a `master` commit: the DAVE voice-receive fix is
merged there but not released on PyPI yet (2.8.0/2.8.1 crash when recording starts).
It needs `libopus` (Debian/Ubuntu: `apt install libopus0`), loaded from
`libopus.so.0` automatically.

## Configuration

Everything you configure lives in one folder, `~/.config/kaltsit/`, read by both
the installed binary and `make run`:

| File | What it is |
|---|---|
| `.env` | settings and API keys; written from the template on first run (mode 0600) |
| `PERSONA.md` | who she is; a missing file keeps the packaged one |
| `MEMORY.md` | standing notes for her; a packaged default tells her to save durable facts as she hears them, your file replaces it, an empty one means no notes |

Every other prompt (reply styles, summary, tool rules) is a packaged `.md` in
`brain/prompts/` and not configurable. Her memory (`memory.jsonl`, `memory.db`,
the archive) lives in `~/.local/share/kaltsit/` (`DATA_DIR`); relative paths in
the config resolve against `~/.config/kaltsit/`.

Logs: every line, DEBUG to ERROR, goes to `~/.local/state/kaltsit/kaltsit.log`
(private, rotated at 5 MB with 3 old files kept). The terminal shows only
`LOG_LEVEL` and up (default `WARNING`), or everything with `kaltsit -v`.
`LOG_LEVEL` is the one key left out of the first-run `~/.config/kaltsit/.env`
(it is in `.env.example`); add it yourself to change it. `kaltsit logs` prints the last 100 lines, `kaltsit logs -f` follows
the log live (Ctrl+C to stop).

Every key is listed and documented in `.env.example`, generated from the
`SETTINGS` table in `src/kaltsit/config.py`, so the two can never drift.

```bash
python -m kaltsit.config --write     # regenerate .env.example
kaltsit --memory-stats               # turns, message chars, summary chars, file + archive size
```

`/config` in the console shows what is actually in effect (secrets masked).

Precedence, highest first: process environment > `.env` > an optional
`config.toml` > defaults in `config.py`. The TOML layer is opt-in: point
`KALTSIT_CONFIG` (or `--config PATH`) at a file, or put `config.toml` in
`~/.config/kaltsit/`. Secrets (`BRAIN_API_KEY`, `STT_API_KEY`, `TTS_API_KEY`, `DISCORD_TOKEN`,
`KEENABLE_API_KEY`) are env-only either way, and only the selected engine's
credential is required.

The most-touched keys:

| Key | Default | Notes |
|---|---|---|
| `brain.engine` | `gemma` | env `BRAIN_ENGINE`; `gemma` \| `claude` \| `openrouter` \| `opencode` |
| `brain.model` | empty | env `BRAIN_MODEL`; blank means the engine's own default |
| `brain.base_url` | empty | env `BRAIN_BASE_URL`; blank uses the engine's default (gemma ngrok tunnel, OpenCode Zen) |
| `brain.max_tokens` / `brain.timeout` | `1024` / `60.0` | env `BRAIN_MAX_TOKENS`, `BRAIN_TIMEOUT` |
| `brain.reasoning` | `default` | env `BRAIN_REASONING`; thinking effort, `none` … `max`; `default` sends nothing |
| `brain.tool_calls` | `3` | env `BRAIN_TOOL_CALLS`; hard cap on tool calls per turn |
| `brain.api_key` | env only | `BRAIN_API_KEY`; secret |
| `stt.engine` / `tts.engine` | `elevenlabs` | env `STT_ENGINE`, `TTS_ENGINE`; picks the registered adapter |
| `stt.model` | `scribe_v1` | env `STT_MODEL`; the transcription model |
| `tts.pipelined` | `true` | env `TTS_PIPELINED`; overlap synth with playback |
| `tts.voice_id` | empty | env `TTS_VOICE_ID`; the voice to speak with |
| `tts.model` | `eleven_multilingual_v2` | env `TTS_MODEL` |
| `stt.api_key` / `tts.api_key` | env only | `STT_API_KEY`, `TTS_API_KEY`; engine-agnostic |
| `audio.silence_threshold` | `0.009` | env `SILENCE_THRESHOLD`, RMS gate |
| `audio.input_device` / `audio.output_device` | empty | env `AUDIO_INPUT_DEVICE`, `AUDIO_OUTPUT_DEVICE`; ALSA `hw:` name or index, empty = system default |
| `web.api_key` | `""` | env `KEENABLE_API_KEY` (secret); optional, a key raises the limits |
| `files.roots` | `~` | env `FILES_ROOTS`; comma-separated folders the file tools may read |
| `command.approval` | `ask` | env `COMMAND_APPROVAL`; `ask` or `auto` for `run_command` |
| `command.timeout` | `60.0` | env `COMMAND_TIMEOUT`; seconds before a command is killed |
| `command.approver_id` | `0` | env `COMMAND_APPROVER_ID`; the Discord user whose typed yes approves a command |
| `discord.channel_id` | `0` | env `DISCORD_CHANNEL_ID`; guild channel to answer in, `0` = DMs only |
| `discord.voice_channel_id` | `0` | env `DISCORD_VOICE_CHANNEL_ID`; call channel when the asker is not in one |
| `discord.allowed_users` | `""` | env `DISCORD_ALLOWED_USERS`; comma-separated ids, empty = anyone in the right place |
| `discord.token` | `""` | env `DISCORD_TOKEN` (secret); needed for the bot |
| `memory.keep_turns` | `8` | env `MEMORY_KEEP_TURNS`; recent turns kept verbatim in the prompt and in the active file |
| `memory.summary_at_chars` | `24000` | env `MEMORY_SUMMARY_AT_CHARS`; active file size that triggers folding the older turns into the summary |

## Tests

```bash
make test        # no mic, network or API keys needed
make lint        # ruff check + format check
make typecheck   # pyright
```

## Release

Pushing a `v*` tag runs `.github/workflows/release-deb.yml` on Ubuntu 22.04: checks,
`make build`, then `.github/scripts/build-deb.sh` wraps the binary into
`kaltsit_<version>_amd64.deb` (depends on `libportaudio2` and `libopus0`) and
publishes it with a `SHA256SUMS` file as a GitHub Release. The tag must match the
version in `pyproject.toml` (`v0.1.0` for `0.1.0`). A manual run of the workflow
builds the same `.deb` as an artifact without publishing.

```bash
sudo apt install ./kaltsit_0.1.0_amd64.deb
kaltsit          # first run creates ~/.config/kaltsit/.env; fill it in, run again
```

## Layout

```
src/kaltsit/
├── cli.py              argument parsing + wiring, `kaltsit -h`
├── console.py          the `kaltsit` prompt: /chat, /call, /memory, ...
├── gateways.py         background gateways: start/stop/status, pid files
├── config.py           the only reader of os.environ; SETTINGS table = all config
├── api/                transports, one call each, plain data out:
│                       chat_completions/ opencode/ gemma/ claude/ openrouter/
│                       elevenlabs/ (tts, stt) keenable/ (web)
├── local_gateway/      this machine's mic + speakers: pipeline (the /call loop:
│                       mic → STT → brain → TTS → speakers), vad (pure state
│                       machine), capture, playback, devices
├── brain/              agent (+ build_agent), providers, prompts/ (one .md per
│                       prompt + loader), toolbox,
│                       files (list/read/search), shell (run_command), memory,
│                       store (turn log), compact (summary), topics, knowledge
│                       (facts), fts
├── discord_gateway/    bot, bridge (chat rules), approval (command yes/no),
│                       voice, listen, pcm
├── stt/                engine registry (elevenlabs)
├── tts/                engine registry (elevenlabs) + stream.py (sentence splitting)
└── utils/              errors (KaltsitError hierarchy), common (resample),
                        logs (`kaltsit logs` tail/follow)
```

Adding an LLM provider = one `api/` transport + one class and one registry row in
`brain/providers.py`. Nothing else changes.

## Bring your own speech engine

Both registries hold one entry (`elevenlabs`). Any object satisfying the
pipeline's protocols works; no base class, no registration ceremony beyond two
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
`config.tts`; nothing in `local_gateway/pipeline.py`, `cli.py` or the brain ever learns which
engine you picked. `kaltsit.tts.stream` gives you sentence splitting and the
cancellable producer thread for free.

## Requirements

- Python 3.12 (pinned in `.python-version`)
- An API key for the brain engine you pick, and an ElevenLabs key for voice
- For `/call`: a microphone and speakers
- For Discord voice: `libopus0`
