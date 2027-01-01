# Release verification only. This does not build new study panels.
ROOT := $(realpath ../../..)
PYTHON ?= ../venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
MEMORY_RESULTS ?= $(HOME)/data/research/llm-fundamentals/exp_00610/001_pickup
PAGES ?= $(HOME)/data/research/2027-01-01-continuous
TMPDIR ?= /tmp
# Use one fresh directory for all steps. The archive must be a trusted local build.
WORK ?=
export MEMORY_RESULTS TMPDIR
export PYTHONDONTWRITEBYTECODE := 1
export HF_HUB_OFFLINE := 1
KIT = $(WORK)/continuous-memory/memory
.NOTPARALLEL:
.PHONY: setup required timeline ingest arrivals messages page

setup:
	@test -n "$(WORK)" || { echo "Set WORK to a fresh absolute path"; exit 1; }
	mkdir "$(WORK)"
	cd "$(PAGES)" && sha256sum --quiet -c SHA256SUMS
	unzip -q "$(PAGES)/continuous-memory.zip" -d "$(WORK)"
	test -x "$(KIT)"
	cmp "$(KIT)" "$(ROOT)/memory"
	@for f in "$(WORK)"/continuous-memory/llm-fundamentals/dev/*.py; do cmp "$$f" "../$$(basename "$$f")" || exit 1; done

required:
	@test -n "$(WORK)" && test -x "$(KIT)" || { echo "Run setup with the same WORK first"; exit 1; }

timeline: required
	test ! -e "$(WORK)/notebook.db"
	cp "$(MEMORY_RESULTS)/run/notebook.db" "$(WORK)/notebook.db"
	python3 -B timeline.py "$(KIT)" "$(WORK)/notebook.db" >"$(WORK)/timeline.json"
	cat "$(WORK)/timeline.json"

ingest: required
	python3 -Bu ingest.py "$(KIT)" "$(TMPDIR)" >"$(WORK)/ingest.log"
	tail -30 "$(WORK)/ingest.log"

arrivals: required
	$(PYTHON) -Bu arrival.py "$(KIT)" "$(ROOT)" "$(MODEL)" pilot "$(WORK)/arrival-pilot"
	$(PYTHON) -Bu arrival.py "$(KIT)" "$(ROOT)" "$(MODEL)" run "$(WORK)/arrival-run"

messages: required
	$(PYTHON) -Bu packet.py "$(KIT)" "$(MODEL)" "$(WORK)"

page:
	test -n "$(WORK)"
	python3 -B updates.py "$(MEMORY_RESULTS)" "$(WORK)" "$(WORK)/updates.html"
	node updates_test.cjs "$(WORK)"
