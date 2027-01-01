PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
SRC ?= $(DATA)/exp_00603/001_history
OUT ?= $(DATA)/exp_00604/002_choices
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
	cd ../dev && python3 -B -m unittest test_continuous test_handovers test_memory_choices
pilot run verify:
	timeout 2050 $(PYTHON) -Bu ../dev/memory_choices.py $@ "$(MODEL)" "$(SRC)" "$(OUT)"
audit:
	python3 -B ../dev/memory_choices_audit.py "$(SRC)" "$(OUT)"

PAGE ?= $(HOME)/data/research/2027-01-01-continuous/choices.html
.PHONY: page ask
page:
	python3 -B ../dev/memory_choice_page.py "$(OUT)" "$(PAGE)"
ask:
	$(PYTHON) -B ../dev/memory_ask.py "$(SRC)/run/journal.jsonl" --model "$(MODEL)" --desk day-1 --item coin --at 12 < questions.txt
