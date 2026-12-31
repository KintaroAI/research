PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00457/001_reindex
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export RAYON_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_reindex.py
preflight run verify:
	timeout 1500 $(PYTHON) -Bu ../dev/subword_reindex.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1500 $(PYTHON) -Bu ../dev/audit457.py $(ARGS)

.PHONY: view
view:
	$(PYTHON) -B ../dev/reindex_view.py "$(OUT)"
