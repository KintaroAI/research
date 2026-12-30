PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00322/001_backread
F257 ?= $(DATA)/exp_00257/001_corpus
F259 ?= $(DATA)/exp_00259/001_slots
F311 ?= $(DATA)/exp_00311/001_recheck
F320 ?= $(DATA)/exp_00320/001_tworeaders
F314 ?= $(DATA)/exp_00314/001_dose
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_backread.py
preflight run verify:
	timeout 1500 $(PYTHON) -Bu ../dev/subword_backread.py $@ "$(OUT)" "$(F257)" "$(F259)" "$(F311)" "$(F314)" "$(F320)"
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit322.py "$(OUT)" "$(F257)" "$(F259)" "$(F311)" "$(F314)" "$(F320)"
