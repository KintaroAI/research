PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00281/001_matched
F257 ?= $(DATA)/exp_00257/001_corpus
F278 ?= $(DATA)/exp_00278/001_expanded
CACHE ?= /tmp/tinystories-f146
ARGS = "$(OUT)" "$(F257)" "$(F278)" "$(CACHE)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export RAYON_NUM_THREADS := 12
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_matched.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_matched.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 2400 $(PYTHON) -Bu ../dev/audit281.py $(ARGS)
