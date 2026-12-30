PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00368/001_attachments
ARGS = "$(OUT)" "$(DATA)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export RAYON_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_attachments.py
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/subword_attachments.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 3600 $(PYTHON) -Bu ../dev/audit368.py $(ARGS)
