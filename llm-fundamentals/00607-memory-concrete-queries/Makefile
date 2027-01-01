PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
SRC ?= $(DATA)/exp_00603/001_history
OUT ?= $(DATA)/exp_00607/001_queries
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
	cd ../dev && python3 -B -m unittest test_continuous test_handovers test_memory_choices test_memory_program test_memory_concrete
pilot run verify:
	timeout 1100 $(PYTHON) -Bu ../dev/memory_concrete.py $@ "$(MODEL)" "$(SRC)" "$(OUT)"
audit:
	python3 -B ../dev/memory_concrete_audit.py "$(SRC)" "$(OUT)"

HTML ?= $(HOME)/data/research/2027-01-01-continuous/questions.html
.PHONY: details page
details:
	python3 -B ../dev/memory_concrete_summary.py "$(OUT)" >"$(OUT)/details.json"
page:
	python3 -B ../dev/memory_concrete_page.py "$(OUT)" "$(HTML)"
