PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
FIXED ?= $(ROOT)/exp_00102
BASE ?= $(ROOT)/exp_00109/001_absence
SINGLE ?= $(ROOT)/exp_00111/001_single
UP ?= $(ROOT)/exp_00113/001_return
OUT ?= $(ROOT)/exp_00119/001_progress
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run SG GS score verify compare page
test:
	cd ../dev && CUDA_VISIBLE_DEVICES= $(abspath $(PYTHON)) -B -m unittest -v test_own_progress test_verify_progress
run: SG GS
SG GS: test
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/own_progress.py "$(FIXED)" "$(BASE)" "$(SINGLE)" "$(UP)" "$(OUT)" $@
score:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/progress_score.py "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_progress.py "$(FIXED)" "$(BASE)" "$(SINGLE)" "$(UP)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_progress.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
page:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/progress_page.py "$(OUT)"
