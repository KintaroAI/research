PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
OUT ?= $(DATA)/exp_00596/001_covariance
.PHONY: test pilot fit run verify audit
test:
	$(PYTHON) -B ../dev/test_memory_covariance.py
pilot fit run verify:
	timeout 920 $(PYTHON) -Bu ../dev/memory_keys.py $@ "$(MODEL)" "$(OUT)" "$(DATA)"
audit:
	python3 -B ../dev/memory_covariance_audit.py "$(OUT)"

.PHONY: rounding
rounding:
	$(PYTHON) -B ../dev/memory_rounding.py "$(MODEL)" "$(DATA)" "$(OUT)"
