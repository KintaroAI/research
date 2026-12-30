PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00351/001_origin
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_origin.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_origin.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1800 $(PYTHON) -B ../dev/audit351.py $(ARGS)
