PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
SRC ?= $(DATA)/exp_00608/001_reading
OUT ?= $(DATA)/exp_00609/001_notes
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
	cd ../dev && python3 -B -m unittest test_reading_index test_reading_cases test_reading_cli test_reading_notes test_reading_book
pilot run verify:
	timeout 5400 $(PYTHON) -Bu ../dev/memory_note_rank.py $@ "$(MODEL)" "$(SRC)" "$(OUT)"
audit:
	$(PYTHON) -B ../dev/reading_note_audit.py "$(SRC)" "$(OUT)" "$(MODEL)"

HTML ?= $(HOME)/data/research/2027-01-01-continuous/notes.html
.PHONY: page
page:
	$(PYTHON) -B ../dev/reading_note_page.py "$(SRC)" "$(OUT)" "$(HTML)" --model "$(MODEL)"
