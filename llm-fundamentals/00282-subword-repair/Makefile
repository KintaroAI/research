PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00282/001_repair
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F266 ?= $(DATA)/exp_00266/001_precision
F270 ?= $(DATA)/exp_00270/001_binary
F280 ?= $(DATA)/exp_00280/001_trits
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_repair.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_repair.py $@ "$(OUT)" "$(F257)" "$(F263)" "$(F266)" "$(F270)" "$(F280)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1200 $(PYTHON) -B ../dev/audit282.py "$(OUT)" "$(F257)" "$(F263)" "$(F266)" "$(F270)" "$(F280)"
