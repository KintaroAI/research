PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00591/001_bridge
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(if $(filter score verify,$(MAKECMDGOALS)),1,$(if $(filter single,$(ARM)),0,1))
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
ARM ?= joint
.PHONY: writer pilot train score verify audit
writer:
	$(PYTHON) -B ../dev/test_memory_eight.py
	$(PYTHON) -B ../dev/memory_eight.py "$(DATA)"
combine pilot train score verify:
	timeout 2600 $(PYTHON) -Bu ../dev/memory_bridge.py $@ "$(MODEL)" "$(OUT)" "$(DATA)" "$(ARM)"
audit:
	python3 -B ../dev/memory_bridge_audit.py "$(OUT)"
