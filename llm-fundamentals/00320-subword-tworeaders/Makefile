PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00320/001_tworeaders
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F263 ?= $(DATA)/exp_00263/001_recursive
F292 ?= $(DATA)/exp_00292/001_integrity
F296 ?= $(DATA)/exp_00296/001_prevention
F314 ?= $(DATA)/exp_00314/001_dose
ARGS = "$(OUT)" "$(F257)" "$(F259)" "$(F263)" "$(F292)" "$(F296)" "$(F314)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 2
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	F257_CORPUS="$(F257)" F292_PANEL="$(F292)" CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_tworeaders.py
preflight run verify:
	timeout 3300 $(PYTHON) -Bu ../dev/subword_tworeaders.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 3300 $(PYTHON) -Bu ../dev/audit320.py $(ARGS)
