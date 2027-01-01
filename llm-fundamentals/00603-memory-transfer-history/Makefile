PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00603/001_history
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
	cd ../dev && python3 -B -m unittest test_continuous test_handovers
pilot run verify:
	timeout 1300 $(PYTHON) -Bu ../dev/handovers.py $@ "$(MODEL)" "$(OUT)"
audit:
	python3 -B ../dev/handovers_audit.py "$(OUT)"
PAGE ?= $(HOME)/data/research/2027-01-01-continuous/transfers.html
.PHONY: page demo
page:
	python3 -B ../dev/handovers_page.py "$(OUT)" "$(PAGE)"
demo:
	python3 -B ../dev/handover_cli.py --demo
