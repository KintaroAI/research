PYTHON ?= ../dev/venv/bin/python
CPU ?= python3
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00178/001_replay
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F174 ?= $(DATA)/exp_00174/001_routes
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test capture preflight run verify demo page
test:
	$(CPU) -B ../dev/test_attention_replay.py
capture:
	$(PYTHON) -Bu ../dev/attention_capture.py "$(OUT)" "$(CACHE)" "$(F157)"
preflight run verify:
	$(CPU) -Bu ../dev/attention_benchmark.py $@ "$(OUT)" "$(F174)"
demo:
	$(CPU) -B ../dev/attention_replay.py "$(OUT)/pack" --case report-1461 --layer 2 --head 1 --positions 4095,8191 --plugin ../dev/attention_example.py --out "$(OUT)/example"
page:
	$(CPU) -B ../dev/attention_page.py "$(OUT)"
.PHONY: matrices
matrices:
	$(CPU) -B ../dev/attention_replay.py "$(OUT)/pack" --case report-1461 --layer 2 --head 1 --positions all --methods Full,Tree --out "$(OUT)/matrices"
.PHONY: check-matrices
check-matrices:
	$(CPU) -B ../dev/check_attention_matrices.py "$(OUT)"
