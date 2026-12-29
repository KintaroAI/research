CPU ?= python3
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00179/001_sharing
F178 ?= $(DATA)/exp_00178/001_replay
WORKERS ?= 8
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify
test:
	$(CPU) -B ../dev/test_attention_sharing.py
preflight run verify:
	$(CPU) -Bu ../dev/attention_sharing.py $@ "$(OUT)" "$(F178)" "$(WORKERS)"
