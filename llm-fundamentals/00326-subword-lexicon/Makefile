PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00326/001_lexicon
F257 ?= $(DATA)/exp_00257/001_corpus
F299 ?= $(DATA)/exp_00299/001_adjacent
F310 ?= $(DATA)/exp_00310/001_breadth
F312 ?= $(DATA)/exp_00312/001_widerate
F313 ?= $(DATA)/exp_00313/001_filtered
F315 ?= $(DATA)/exp_00315/001_countwords
ARGS = "$(OUT)" "$(F257)" "$(F299)" "$(F310)" "$(F312)" "$(F313)" "$(F315)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export PYTHONDONTWRITEBYTECODE := 1
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_lexicon.py
preflight run verify:
	timeout 6000 $(PYTHON) -Bu ../dev/subword_lexicon.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 6000 $(PYTHON) -Bu ../dev/audit326.py $(ARGS)
