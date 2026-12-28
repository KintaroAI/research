PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00109/001_absence
CHALLENGER ?= $(ROOT)/exp_00110
OUT ?= $(ROOT)/exp_00111/001_single
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run SG GS score verify compare page
test:
	cd ../dev && CUDA_VISIBLE_DEVICES=$(SG_GPU) BASE="$(abspath $(BASE))" $(abspath $(PYTHON)) -B -m unittest -v test_one_learner test_verify_single
run: SG GS
SG GS: test
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/one_learner.py "$(BASE)" "$(OUT)" $@
score:
	$(PYTHON) -Bu ../dev/single_score.py "$(BASE)" "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES=$(SG_GPU),$(GS_GPU) $(PYTHON) -Bu ../dev/verify_single.py "$(BASE)" "$(OUT)" --device cuda --challenger "$(CHALLENGER)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_single.py "$(OUT)" "$(REPEAT)" --compare
page:
	$(PYTHON) -Bu ../dev/single_page.py "$(OUT)"
