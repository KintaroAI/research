PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
OUT ?= $(DATA)/exp_00599/001_repair
.PHONY: test pilot fit run verify audit
test:
	python3 -B ../dev/test_memory_avl.py
	$(PYTHON) -B ../dev/test_memory_repair.py
pilot fit run verify:
	timeout 720 $(PYTHON) -Bu ../dev/memory_repair.py $@ "$(MODEL)" "$(OUT)" "$(DATA)"
audit:
	$(PYTHON) -B ../dev/memory_repair_audit.py "$(OUT)"
PAGE ?= $(HOME)/data/research/2026-12-31-frozen
.PHONY: page
page:
	python3 -B ../dev/memory_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_city_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_index_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_recall_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_repair_browser.py "$(DATA)" "$(PAGE)"
