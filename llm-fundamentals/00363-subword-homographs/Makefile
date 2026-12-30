PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00363/001_homographs
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export RAYON_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := true
.PHONY: test pool prepare preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_homographs.py
pool prepare:
	CUDA_VISIBLE_DEVICES="" timeout 3600 $(PYTHON) -Bu ../dev/sense_panel.py $@ $(ARGS)
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/subword_homographs.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 3600 $(PYTHON) -Bu ../dev/audit363.py $(ARGS)
