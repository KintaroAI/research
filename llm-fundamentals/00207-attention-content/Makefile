PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00207/001_content
F178 ?= $(DATA)/exp_00178/001_replay
F203 ?= $(DATA)/exp_00203/001_idle
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(F178)" "$(F203)"
.PHONY: test preflight run verify
test:
	$(PYTHON) -B ../dev/test_attention_content.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/attention_content.py $@ $(INPUTS)
