PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
OUT ?= $(DATA)/exp_00594/001_objective
ARM ?= teacher
.PHONY: test pilot combine train score verify audit
test:
	$(PYTHON) -B ../dev/test_memory_objective.py
pilot combine train score verify:
	timeout 2650 $(PYTHON) -Bu ../dev/memory_objective.py $@ "$(MODEL)" "$(OUT)" "$(DATA)" "$(ARM)"
audit:
	python3 -B ../dev/memory_objective_audit.py "$(OUT)"
PAGE ?= $(HOME)/data/research/2026-12-31-frozen
.PHONY: page
page:
	python3 -B ../dev/memory_browser.py "$(DATA)" "$(PAGE)"
