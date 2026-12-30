PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00252/001_position
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F231 ?= $(DATA)/exp_00231/001_tune
F238 ?= $(DATA)/exp_00238/001_tune
F240 ?= $(DATA)/exp_00240/001_prefill
F241 ?= $(DATA)/exp_00241/001_adapt
F242 ?= $(DATA)/exp_00242/001_transfer
F244 ?= $(DATA)/exp_00244/001_precision
F245 ?= $(DATA)/exp_00245/001_combined
F249 ?= $(DATA)/exp_00249/001_length
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F231)" "$(F238)" "$(F240)" "$(F241)" "$(F242)" "$(F244)" "$(F245)" "$(F249)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_path_position.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/path_position.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit252.py "$(OUT)"
.PHONY: blocked
blocked:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit252_blocked.py $(INPUTS)
