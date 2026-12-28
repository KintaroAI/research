PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00101
FIXED ?= $(ROOT)/exp_00102
MIXED ?= $(ROOT)/exp_00107
BASE ?= $(ROOT)/exp_00109/001_absence
RETRO ?= $(ROOT)/exp_00110
SINGLE ?= $(ROOT)/exp_00111/001_single
OUT ?= $(ROOT)/exp_00112
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test data run SG GS score verify page compare
test:
	cd ../dev && CUDA_VISIBLE_DEVICES= $(abspath $(PYTHON)) -B -m unittest -v test_guarded_access
data:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/guarded_text.py "$(TREE)" "$(FIXED)" "$(MIXED)" "$(BASE)" "$(OUT)"
run: SG GS
SG GS: test data
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/guarded_access.py "$(FIXED)" "$(BASE)" "$(SINGLE)" "$(OUT)" $@
score:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/guarded_score.py "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_guarded.py "$(TREE)" "$(FIXED)" "$(MIXED)" "$(BASE)" "$(RETRO)" "$(SINGLE)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/guarded_page.py "$(OUT)"
compare:
	test -n "$(REPEAT)"
	CUDA_VISIBLE_DEVICES= $(PYTHON) -Bu ../dev/verify_guarded.py --compare "$(OUT)" "$(REPEAT)"
