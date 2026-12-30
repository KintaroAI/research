PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00374/001_usefulbits
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F263 ?= $(DATA)/exp_00263/001_recursive
F284 ?= $(DATA)/exp_00284/001_adapt
F289 ?= $(DATA)/exp_00289/001_preserve
F293 ?= $(DATA)/exp_00293/001_prefix
F280 ?= $(DATA)/exp_00280/001_trits
F314 ?= $(DATA)/exp_00314/001_dose
F323 ?= $(DATA)/exp_00323/001_deploy
F346 ?= $(DATA)/exp_00346/001_fourbits
F357 ?= $(DATA)/exp_00357/001_bitdepth
F367 ?= $(DATA)/exp_00367/001_shortbits
ARGS = "$(OUT)" "$(F257)" "$(F258)" "$(F263)" "$(F284)" "$(F289)" "$(F293)" "$(F280)" "$(F314)" "$(F323)" "$(F346)" "$(F357)" "$(F367)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_usefulbits.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_usefulbits.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/audit374.py $(ARGS)
