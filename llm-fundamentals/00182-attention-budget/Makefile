CPU ?= python3
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00182/001_budget
F178 ?= $(DATA)/exp_00178/001_replay
WORKERS ?= 10
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify
test:
	$(CPU) -B ../dev/test_attention_budget.py
preflight run verify:
	timeout 900 $(CPU) -Bu ../dev/attention_budget.py $@ "$(OUT)" "$(F178)" "$(WORKERS)"
