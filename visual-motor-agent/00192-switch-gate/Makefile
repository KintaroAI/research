# Task 00206. CPU inference on frozen vm-00190 checkpoints.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00192
GATED ?= $(DATA)/exp_00191
PREVIOUS ?= $(DATA)/exp_00190
MIXED ?= $(DATA)/exp_00170
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))" --mixed "$(abspath $(MIXED))"
EVAL = $(ARGS) --gated "$(abspath $(GATED))"
JOBS := Court_s1 Court_s2 Discs_s1 Discs_s2
LABEL = $(subst _, ,$@)

.PHONY: choices $(JOBS) tables check media test inputs replay
choices: $(JOBS)

inputs:
	cd "$(abspath $(PREVIOUS))" && sha256sum --quiet -c SHA256RESULT
	cd "$(abspath $(GATED))" && sha256sum --quiet -c SHA256RESULT

$(JOBS):
	@mkdir -p "$(DEST)"
	@cd ../dev && { $(CPU) gate.py $(ARGS) --ordinary --first $(word 1,$(LABEL)) --seed $(patsubst s%,%,$(word 2,$(LABEL))) \
		> "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

tables:
	cd ../dev && $(CPU) switch_gate_eval.py $(EVAL) > "$(DEST)/tables.md.tmp" \
		&& mv "$(DEST)/tables.md.tmp" "$(DEST)/tables.md"

check:
	cd ../dev && $(CPU) switch_gate_check.py $(EVAL)

media:
	cd ../dev && $(CPU) switch_gate_media.py $(EVAL) --images "$(abspath $(IMAGES))"

replay:
	cd ../dev && $(CPU) gate_replay.py $(ARGS) --ordinary

test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_switch_gate_*.py tests/test_gate_*.py tests/test_consolidation*.py
