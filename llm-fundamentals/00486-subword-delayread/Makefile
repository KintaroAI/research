PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00486/001_delayread
CACHE ?= $(DATA)/exp_00146/cache
ARGS = "$(CACHE)" "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export RAYON_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: reserve test preflight run verify audit
reserve:
	CUDA_VISIBLE_DEVICES="" timeout 1500 $(PYTHON) -Bu ../dev/delayread_data.py reserve $(ARGS)
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_delayread.py
preflight run verify:
	$(if $(filter verify,$@),CUDA_VISIBLE_DEVICES="" timeout 1500 $(PYTHON) -Bu ../dev/delayread_data.py verify $(ARGS))
	timeout 1500 $(PYTHON) -Bu ../dev/subword_delayread.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1500 $(PYTHON) -Bu ../dev/audit486.py $(ARGS)
