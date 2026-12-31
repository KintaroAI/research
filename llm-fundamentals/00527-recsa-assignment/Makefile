PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00527/001_assignment
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_recsa_assignment.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/recsa_assignment.py $@ "$(OUT)" "$(DATA)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit527.py "$(OUT)" "$(DATA)"
