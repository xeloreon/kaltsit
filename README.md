# Kal'tsit

Kal'tsit is a personal AI companion you can talk to by text or voice: in a terminal
console, through your own mic and speakers, and on Discord (text channels and voice
calls). It is one Kal'tsit with one memory, wherever you talk to her. She can
remember facts about you, search the web, read your files and, with your approval,
run shell commands.

## Install

### Ubuntu (.deb)

Download `kaltsit_<version>_amd64.deb` from the
[latest release](https://github.com/xeloreon/kaltsit/releases/latest), then:

```bash
sudo apt install ./kaltsit_<version>_amd64.deb
kaltsit
```

The first run creates `~/.config/kaltsit/.env`. Put your API keys in it (at least
`BRAIN_API_KEY`; ElevenLabs keys for voice, `DISCORD_TOKEN` for Discord), then run
`kaltsit` again. `kaltsit -h` lists every command.

### From source

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/xeloreon/kaltsit.git
cd kaltsit
make sync    # install with every extra
make run     # open the console
```

The config folder is the same: `~/.config/kaltsit/.env`, created on the first run.
