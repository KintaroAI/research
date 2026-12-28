PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00101
FIXED ?= $(ROOT)/exp_00102
MIXED ?= $(ROOT)/exp_00107
BASE ?= $(ROOT)/exp_00109/001_absence
SINGLE ?= $(ROOT)/exp_00111/001_single
PRIOR ?= $(ROOT)/exp_00112
OUT ?= $(ROOT)/exp_00114
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1

.PHONY: test data run SG GS score verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_early_commitment
data:
	$(PYTHON) -Bu ../dev/commitment_text.py "$(TREE)" "$(FIXED)" "$(MIXED)" "$(BASE)" "$(PRIOR)" "$(OUT)"
run: SG GS
SG GS: test data
	$(PYTHON) -Bu ../dev/early_commitment.py "$(FIXED)" "$(BASE)" "$(SINGLE)" "$(PRIOR)" "$(OUT)" $@
score:
	$(PYTHON) -Bu ../dev/commitment_score.py "$(PRIOR)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_commitment.py "$(TREE)" "$(FIXED)" "$(MIXED)" "$(BASE)" "$(SINGLE)" "$(PRIOR)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_commitment.py --compare "$(OUT)" "$(REPEAT)"
page:
	$(PYTHON) -Bu ../dev/commitment_page.py "$(OUT)"
