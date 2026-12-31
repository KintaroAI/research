PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00483/001_silence
F476 ?= $(DATA)/exp_00476/001_tagtest
F471 ?= $(DATA)/exp_00471/001_tags
override export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(F476)" "$(F471)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_silence.py
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/subword_silence.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 3600 $(PYTHON) -B ../dev/audit483.py $(INPUTS)
