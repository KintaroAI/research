PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
OUT ?= $(DATA)/exp_00602/001_transfer-roles
.PHONY: test pilot run verify audit
test:
	$(PYTHON) -B ../dev/memory_roles.py test
pilot run verify:
	timeout 135 $(PYTHON) -Bu ../dev/memory_roles.py $@ "$(MODEL)" "$(OUT)" "$(DATA)"
audit:
	$(PYTHON) -B ../dev/memory_roles_audit.py "$(OUT)"
PAGE ?= $(HOME)/data/research/2026-12-31-frozen
.PHONY: page
page:
	python3 -B ../dev/memory_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_city_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_index_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_recall_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_repair_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_width_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_insufficient_browser.py "$(DATA)" "$(PAGE)"
	python3 -B ../dev/memory_roles_browser.py "$(DATA)" "$(PAGE)"

.PHONY: clusters
clusters:
	$(PYTHON) -B ../dev/memory_role_clusters.py "$(OUT)"
