PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00158/001_names
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
F156 ?= $(HOME)/data/research/llm-fundamentals/exp_00156/001_stories
RUN = $(PYTHON) -Bu ../dev/normalized_name.py
.PHONY: preflight audit_pilot run verify page
preflight:
	$(RUN) setup "$(OUT)" "$(F156)"
audit_pilot:
	$(RUN) pilot "$(OUT)" "$(F156)"
run:
	$(RUN) run "$(OUT)" "$(F156)"
verify:
	$(RUN) verify "$(OUT)" "$(F156)"
page:
	$(RUN) page "$(OUT)" "$(F156)"
