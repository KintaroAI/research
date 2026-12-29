CPU ?= python3
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00206/001_credit
F178 ?= $(DATA)/exp_00178/001_replay
WORKERS ?= 4
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify
test:
	$(CPU) -B ../dev/test_attention_credit.py
preflight run verify:
	timeout 600 $(CPU) -Bu ../dev/attention_credit.py $@ "$(OUT)" "$(F178)" "$(WORKERS)"
.PHONY: audit
audit:
	timeout 600 $(CPU) -B ../dev/audit206.py "$(OUT)" "$(F178)"
