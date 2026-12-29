PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00211/001_transfer
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F189 ?= $(DATA)/exp_00189/001_transfer
F208 ?= $(DATA)/exp_00208/001_menu
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F189)" "$(F208)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" timeout 720 $(PYTHON) -B ../dev/test_menu_transfer.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/menu_transfer.py $@ $(INPUTS)
.PHONY: audit
audit:
	CUDA_VISIBLE_DEVICES="" timeout 720 $(PYTHON) -B ../dev/audit211.py "$(OUT)" "$(F189)" "$(F208)"
