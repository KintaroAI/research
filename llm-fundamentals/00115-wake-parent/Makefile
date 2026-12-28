PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00109/001_absence
UP ?= $(ROOT)/exp_00113/001_return
OUT ?= $(ROOT)/exp_00115/001_wake
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run SG GS score verify compare page
test:
	cd ../dev && CUDA_VISIBLE_DEVICES= $(abspath $(PYTHON)) -B -m unittest -v test_wake_parent test_verify_wake
run: SG GS
SG GS: test
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/wake_parent.py "$(BASE)" "$(UP)" "$(OUT)" $@
score:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/wake_score.py "$(UP)" "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_wake.py "$(BASE)" "$(UP)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_wake.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
page:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/wake_page.py "$(OUT)"
