PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00109/001_absence
UP ?= $(ROOT)/exp_00113/001_return
WAKE ?= $(ROOT)/exp_00115/001_wake
OUT ?= $(ROOT)/exp_00117/001_spelling
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run SG GS score page verify compare
test:
	cd ../dev && CUDA_VISIBLE_DEVICES= $(abspath $(PYTHON)) -B -m unittest -v test_shared_spelling test_verify_spelling
run: SG GS
SG GS: test
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/shared_spelling.py "$(BASE)" "$(UP)" "$(OUT)" $@
score:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/spelling_score.py "$(UP)" "$(WAKE)" "$(OUT)"
page:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/spelling_page.py "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_spelling.py "$(BASE)" "$(UP)" "$(WAKE)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_spelling.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
