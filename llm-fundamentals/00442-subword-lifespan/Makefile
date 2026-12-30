PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00442/001_lifespan
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 4
export OMP_NUM_THREADS := 4
export RAYON_NUM_THREADS := 4
export TOKENIZERS_PARALLELISM := false
export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_lifespan.py
preflight run verify:
	timeout $(if $(filter run,$@),6000,1200) $(PYTHON) -Bu ../dev/subword_lifespan.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1200 $(PYTHON) -Bu ../dev/audit442.py $(ARGS)
.PHONY: view
view:
	$(PYTHON) -B ../dev/lifespan_view.py "$(OUT)"
