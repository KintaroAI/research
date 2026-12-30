PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00283/001_bridge
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F276 ?= $(DATA)/exp_00276/001_open
F278 ?= $(DATA)/exp_00278/001_expanded
F281 ?= $(DATA)/exp_00281/001_matched
ARGS = "$(OUT)" "$(F257)" "$(F263)" "$(F276)" "$(F278)" "$(F281)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_bridge.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_bridge.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2400 $(PYTHON) -B ../dev/audit283.py $(ARGS)
