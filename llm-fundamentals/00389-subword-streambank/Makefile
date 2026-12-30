PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00389/001_streambank
CACHE ?= /tmp/loglm-4aJuAh/cache
ARGS = "$(OUT)" "$(DATA)" "$(CACHE)"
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
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_streambank.py
preflight run verify:
	timeout 2100 $(PYTHON) -Bu ../dev/subword_streambank.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2100 $(PYTHON) -Bu ../dev/audit389.py $(ARGS)
