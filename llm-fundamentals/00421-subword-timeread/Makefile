PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00421/001_timeread
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
export TOKENIZERS_PARALLELISM := false
export RAYON_NUM_THREADS := 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_timeread.py
preflight run verify:
	timeout 1300 $(PYTHON) -Bu ../dev/subword_timeread.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1300 $(PYTHON) -Bu ../dev/audit421.py $(ARGS)
