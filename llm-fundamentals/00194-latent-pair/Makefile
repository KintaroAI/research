PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00194/001_pair
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F190 ?= $(DATA)/exp_00190/001_message
F191 ?= $(DATA)/exp_00191/001_recipient
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F190)" "$(F191)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_latent_pair.py
preflight run verify:
	timeout 240 $(PYTHON) -Bu ../dev/latent_pair.py $@ $(INPUTS)
F193 ?= $(DATA)/exp_00193/001_edits
.PHONY: audit
audit:
	$(PYTHON) -Bu ../dev/audit_latent_pair.py $(INPUTS) "$(F193)"
