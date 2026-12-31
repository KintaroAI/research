PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
OUT ?= $(DATA)/exp_00595/001_reuse
.PHONY: test pilot run verify audit
test:
	$(PYTHON) -B ../dev/test_memory_reuse.py
	python3 -B ../dev/memory_reuse_audit.py --self-test
pilot run verify:
	timeout 1380 $(PYTHON) -Bu ../dev/memory_reuse.py $@ "$(MODEL)" "$(OUT)" "$(DATA)"
audit:
	python3 -B ../dev/memory_reuse_audit.py "$(OUT)"
	python3 -B ../dev/memory_failure.py "$(OUT)"

.PHONY: match rematch
match rematch:
	timeout 620 $(PYTHON) -Bu ../dev/memory_matched.py "$(MODEL)" "$(OUT)" "$(DATA)" $@

PAGE ?= $(HOME)/data/research/2026-12-31-frozen
.PHONY: page
page:
	python3 -B ../dev/memory_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_city_browser.py "$(DATA)" "$(PAGE)"

.PHONY: check-match
check-match:
	python3 -B ../dev/memory_failure.py "$(OUT)" matched
