PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00551/001_finalists
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_finalists.py
preflight run verify:
	timeout 5400 $(PYTHON) -Bu ../dev/recsa_finalists.py $@ "$(OUT)" "$(DATA)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit551.py "$(OUT)" "$(DATA)"
