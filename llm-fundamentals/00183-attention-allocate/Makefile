CPU ?= python3
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00183/001_allocate
F182 ?= $(DATA)/exp_00182/001_budget
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify
test:
	$(CPU) -B ../dev/test_attention_allocate.py
preflight run verify:
	timeout 600 $(CPU) -Bu ../dev/attention_allocate.py $@ "$(OUT)" "$(F182)"
