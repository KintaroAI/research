PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00316/001_doseroles
F257 ?= $(DATA)/exp_00257/001_corpus
F263 ?= $(DATA)/exp_00263/001_recursive
F285 ?= $(DATA)/exp_00285/001_handoff
F296 ?= $(DATA)/exp_00296/001_prevention
F297 ?= $(DATA)/exp_00297/001_roleprobe
F300 ?= $(DATA)/exp_00300/001_unfold
F302 ?= $(DATA)/exp_00302/001_roletransfer
F314 ?= $(DATA)/exp_00314/001_dose
ARGS = "$(OUT)" "$(F257)" "$(F263)" "$(F285)" "$(F296)" "$(F297)" "$(F300)" "$(F302)" "$(F314)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_doseroles.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_doseroles.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 2400 $(PYTHON) -B ../dev/audit316.py $(ARGS)
