PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00358/001_actions
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
export RAYON_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := true
.PHONY: test prepare preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_actions.py
prepare:
	CUDA_VISIBLE_DEVICES="" timeout 3600 $(PYTHON) -Bu ../dev/action_panel.py $(ARGS)
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/subword_actions.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 3600 $(PYTHON) -Bu ../dev/audit358.py $(ARGS)
