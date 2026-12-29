PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00152/001_names
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
F154 ?= $(HOME)/data/research/llm-fundamentals/exp_00154/001_stories
.PHONY: preflight audit_pilot run verify page
preflight:
	$(PYTHON) -Bu ../dev/story_name.py setup "$(OUT)" "$(F154)"
audit_pilot:
	$(PYTHON) -Bu ../dev/check_story_name.py "$(OUT)" "$(F154)" --pilot
run:
	$(PYTHON) -Bu ../dev/story_name.py run "$(OUT)" "$(F154)"
verify:
	$(PYTHON) -Bu ../dev/check_story_name.py "$(OUT)" "$(F154)"
page:
	$(PYTHON) -Bu ../dev/story_name_page.py "$(OUT)"

.PHONY: eligibility
eligibility:
	$(PYTHON) -Bu ../dev/story_name_inputs.py "$(OUT)" "$(F154)"
