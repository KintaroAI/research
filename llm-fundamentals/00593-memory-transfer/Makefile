PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
OUT ?= $(DATA)/exp_00593/001_transfer
.PHONY: test pilot run verify audit
test:
	$(PYTHON) -B ../dev/test_memory_transfer.py
	$(PYTHON) -B ../dev/test_memory_alignment.py
pilot run verify:
	timeout 1550 $(PYTHON) -Bu ../dev/memory_transfer.py $@ "$(MODEL)" "$(OUT)" "$(DATA)"
audit:
	python3 -B ../dev/memory_transfer_audit.py "$(OUT)"
