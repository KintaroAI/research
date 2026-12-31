PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
CACHE ?= /tmp/tinystories-f146
OUT ?= $(DATA)/exp_00535/001_naturalguard
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1,0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_recsa_naturalguard.py
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/recsa_naturalguard.py $@ "$(OUT)" "$(DATA)" "$(CACHE)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit535.py "$(OUT)" "$(DATA)" "$(CACHE)"
