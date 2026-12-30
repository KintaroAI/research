PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00323/001_deploy
F257 ?= $(DATA)/exp_00257/001_corpus
F258 ?= $(DATA)/exp_00258/001_dense
F263 ?= $(DATA)/exp_00263/001_recursive
F284 ?= $(DATA)/exp_00284/001_adapt
F289 ?= $(DATA)/exp_00289/001_preserve
F293 ?= $(DATA)/exp_00293/001_prefix
F301 ?= $(DATA)/exp_00301/001_retrieve
F314 ?= $(DATA)/exp_00314/001_dose
F320 ?= $(DATA)/exp_00320/001_tworeaders
ARGS = "$(OUT)" "$(F257)" "$(F258)" "$(F263)" "$(F284)" "$(F289)" "$(F293)" "$(F301)" "$(F314)" "$(F320)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_deploy.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_deploy.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1200 $(PYTHON) -B ../dev/audit323.py $(ARGS)
