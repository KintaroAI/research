PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00412/001_packetbeam
F257 ?= $(DATA)/exp_00257/001_corpus
F348 ?= $(DATA)/exp_00348/001_gap
F357 ?= $(DATA)/exp_00357/001_bitdepth
F367 ?= $(DATA)/exp_00367/001_shortbits
F381 ?= $(DATA)/exp_00381/001_traverse
F398 ?= $(DATA)/exp_00398/001_twinroots
F405 ?= $(DATA)/exp_00405/001_bankread
F410 ?= $(DATA)/exp_00410/001_rerank
ARGS = "$(OUT)" "$(F257)" "$(F348)" "$(F357)" "$(F367)" "$(F381)" "$(F398)" "$(F405)" "$(F410)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_subword_packetbeam.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_packetbeam.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 1200 $(PYTHON) -Bu ../dev/audit412.py $(ARGS)
