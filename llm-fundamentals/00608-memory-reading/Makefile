PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
SRC ?= $(DATA)/exp_00413/001_freshnames
OUT ?= $(DATA)/exp_00608/001_reading
CORPUS ?= ../dev/data/tinystories/TinyStories_all_data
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
	cd ../dev && python3 -B -m unittest test_reading_index test_reading_cases test_reading_cli
pilot run verify:
	timeout 3100 $(PYTHON) -Bu ../dev/memory_reading.py $@ "$(MODEL)" "$(SRC)" "$(CORPUS)" "$(OUT)"
audit:
	python3 -B ../dev/reading_audit.py "$(SRC)" "$(CORPUS)" "$(OUT)"
HTML ?= $(HOME)/data/research/2027-01-01-continuous/reading.html
.PHONY: page
page:
	python3 -B ../dev/reading_page.py "$(OUT)" "$(HTML)"
