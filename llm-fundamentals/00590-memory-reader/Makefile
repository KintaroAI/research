PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00590/001_reader
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
.PHONY: fetch test preflight run verify audit
fetch:
	$(PYTHON) -Bu ../dev/memory_fetch.py "$(MODEL)"
test:
	$(PYTHON) -B ../dev/test_memory_reader.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/memory_reader.py $@ "$(MODEL)" "$(OUT)"
audit:
	python3 -B ../dev/memory_audit.py "$(OUT)"
