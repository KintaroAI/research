CPU ?= python3
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00208/001_menu
F178 ?= $(DATA)/exp_00178/001_replay
F206 ?= $(DATA)/exp_00206/001_credit
WORKERS ?= 4
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify
test:
	$(CPU) -B ../dev/test_attention_menu.py
preflight run verify:
	timeout 600 $(CPU) -Bu ../dev/attention_menu.py $@ "$(OUT)" "$(F178)" "$(F206)" "$(WORKERS)"
.PHONY: audit
audit:
	timeout 600 $(CPU) -B ../dev/audit208.py "$(OUT)" "$(F178)" "$(F206)"
