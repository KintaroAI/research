PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00101
FIXED ?= $(ROOT)/exp_00102
BASE ?= $(ROOT)/exp_00107
OUT ?= $(ROOT)/exp_00109/001_absence
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test data run SG GS score verify verify-full compare page
test:
	cd ../dev && CUDA_VISIBLE_DEVICES=$(SG_GPU) BASE="$(abspath $(BASE))" TREE="$(abspath $(TREE))" $(abspath $(PYTHON)) -B -m unittest -v test_learning_routes test_absence test_absence_score test_verify_absence
data:
	$(PYTHON) -Bu ../dev/absence_text.py "$(TREE)" "$(FIXED)" "$(BASE)" "$(OUT)"
run: SG GS
SG GS: data test
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/absence_train.py "$(TREE)" "$(FIXED)" "$(BASE)" "$(OUT)" $@
score:
	$(PYTHON) -Bu ../dev/absence_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_absence.py "$(TREE)" "$(FIXED)" "$(BASE)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/story_absence_page.py "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_absence.py --compare "$(OUT)" "$(REPEAT)"
verify-full:
	CUDA_VISIBLE_DEVICES=$(SG_GPU),$(GS_GPU) $(PYTHON) -Bu ../dev/verify_absence.py "$(TREE)" "$(FIXED)" "$(BASE)" "$(OUT)" --device cuda
