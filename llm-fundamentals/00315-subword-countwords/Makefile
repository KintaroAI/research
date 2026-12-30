PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00315/001_countwords
F257 ?= $(DATA)/exp_00257/001_corpus
F299 ?= $(DATA)/exp_00299/001_adjacent
F310 ?= $(DATA)/exp_00310/001_breadth
F313 ?= $(DATA)/exp_00313/001_filtered
ARGS = "$(OUT)" "$(F257)" "$(F299)" "$(F310)" "$(F313)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_countwords.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_countwords.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1200 $(PYTHON) -B ../dev/audit315.py $(ARGS)
