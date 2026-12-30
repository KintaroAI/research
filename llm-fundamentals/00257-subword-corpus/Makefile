PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00257/001_corpus
CACHE ?= /tmp/tinystories-f146
export RAYON_NUM_THREADS := 16
export TOKENIZERS_PARALLELISM := true
export CUDA_VISIBLE_DEVICES :=
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_corpus.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_corpus.py $@ "$(OUT)" "$(CACHE)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit257.py "$(OUT)"
