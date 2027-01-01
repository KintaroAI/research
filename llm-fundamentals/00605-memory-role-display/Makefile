PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
SRC ?= $(DATA)/exp_00604/002_choices
OUT ?= $(DATA)/exp_00605/001_display
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
.PHONY: fetch test pilot run verify audit
fetch:
	$(PYTHON) -Bu ../dev/memory_fetch.py "$(MODEL)"
test:
	cd ../dev && python3 -B -m unittest test_continuous test_handovers test_memory_choices test_memory_display
pilot run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/memory_display.py $@ "$(MODEL)" "$(SRC)" "$(OUT)"
audit:
	python3 -B ../dev/memory_display_audit.py "$(SRC)" "$(OUT)"
PAGE ?= $(HOME)/data/research/2027-01-01-continuous/display.html
.PHONY: page
page:
	python3 -B ../dev/memory_display_page.py "$(SRC)" "$(OUT)" "$(PAGE)"
.PHONY: errors
errors:
	python3 -B ../dev/memory_display_errors.py "$(SRC)" "$(OUT)"
