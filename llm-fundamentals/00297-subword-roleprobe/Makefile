PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00297/001_roleprobe
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F263 ?= $(DATA)/exp_00263/001_recursive
F283 ?= $(DATA)/exp_00283/001_bridge
F284 ?= $(DATA)/exp_00284/001_adapt
F285 ?= $(DATA)/exp_00285/001_handoff
ARGS = "$(OUT)" "$(F257)" "$(F258)" "$(F263)" "$(F283)" "$(F284)" "$(F285)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F285_PANEL="$(F285)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_roleprobe.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_roleprobe.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2400 $(PYTHON) -B ../dev/audit297.py $(ARGS)
