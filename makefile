# Prefer the uv-managed venv (Python 3.12) when it exists; fall back to python3.
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: sync run run-stag text once discord build test lint typecheck config print-config memory clean

# Install with every optional extra. `uv sync` prunes extras you leave out, so
# syncing for one extra silently removes the others (and broke a run once).
sync:
	uv sync --extra web --extra discord --extra elevenlabs --extra dev

run: run-stag

run-stag:
	PYTHONPATH=src $(PYTHON) -m kaltsit

# One text turn: no microphone, no TTS. Good for checking the brain.
text:
	PYTHONPATH=src $(PYTHON) -m kaltsit --text "$(PROMPT)"

# Single voice turn, then exit.
once:
	PYTHONPATH=src $(PYTHON) -m kaltsit --once -v

# Discord bot: DMs plus DISCORD_CHANNEL_ID if set.
discord:
	PYTHONPATH=src $(PYTHON) -m kaltsit --discord

# Regenerate .env.example from src/kaltsit/config.py::SETTINGS.
config:
	PYTHONPATH=src $(PYTHON) -m kaltsit.config --write

print-config:
	PYTHONPATH=src $(PYTHON) -m kaltsit --print-config

# How big is memory.jsonl right now: turns, message chars, summary, archive.
memory:
	PYTHONPATH=src $(PYTHON) -m kaltsit --memory-stats

build:
	$(PYTHON) -m PyInstaller --name kaltsit --onefile --paths src \
		--specpath build --workpath build --distpath dist src/kaltsit/__main__.py

# No torch, no model weights, no API keys: core deps only.
test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -t . -v

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

typecheck:
	$(PYTHON) -m pyright

clean:
	rm -rf build dist .pytest_cache .ruff_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
