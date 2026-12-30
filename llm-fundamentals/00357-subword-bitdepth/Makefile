PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00357/001_bitdepth
F257 ?= $(DATA)/exp_00257/001_corpus
F266 ?= $(DATA)/exp_00266/001_precision
F280 ?= $(DATA)/exp_00280/001_trits
F319 ?= $(DATA)/exp_00319/001_tight
F324 ?= $(DATA)/exp_00324/001_deepcopy
F343 ?= $(DATA)/exp_00343/001_breadth
ARGS = "$(OUT)" "$(F257)" "$(F266)" "$(F280)" "$(F319)" "$(F324)" "$(F343)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
# Keep the 4090 first for F357 and F280. F319 uses its original 3090.
export CUDA_VISIBLE_DEVICES ?= 1,0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_bitdepth.py
preflight run verify:
	timeout 5250 $(PYTHON) -Bu ../dev/subword_bitdepth.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit357.py $(ARGS)
