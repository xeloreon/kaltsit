# Prefer the uv-managed venv (Python 3.12) when it exists; fall back to python3.
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: sync run build test lint typecheck clean

# Install with every optional extra. `uv sync` prunes extras you leave out, so
# syncing for one extra silently removes the others (and broke a run once).
sync:
	uv sync --extra web --extra discord --extra elevenlabs --extra dev

# The terminal console (/chat, /call, /memory, /config, /help, /quit); the Discord
# bot runs separately: `kaltsit gateway discord start`.
run:
	PYTHONPATH=src $(PYTHON) -m kaltsit

build:
	$(PYTHON) -m PyInstaller --name kaltsit --onefile --paths src \
		--add-data $(CURDIR)/src/kaltsit/brain/prompts/*.md:kaltsit/brain/prompts \
		--add-data $(CURDIR)/src/kaltsit/brain/skills:kaltsit/brain/skills \
		--copy-metadata kaltsit-ai-agent \
		--specpath build --workpath build --distpath dist src/kaltsit/__main__.py

# No mic, network or API keys needed.
test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -t . -v

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

typecheck:
	$(PYTHON) -m pyright

# Build output, caches and setuptools metadata; never .venv or data/.
clean:
	rm -rf build dist .ruff_cache src/*.egg-info
	find src tests -name '__pycache__' -type d -prune -exec rm -rf {} +
