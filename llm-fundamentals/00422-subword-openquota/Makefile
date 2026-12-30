PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00422/001_openquota
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export RAYON_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_openquota.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/subword_openquota.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 720 $(PYTHON) -Bu ../dev/audit422.py $(ARGS)
