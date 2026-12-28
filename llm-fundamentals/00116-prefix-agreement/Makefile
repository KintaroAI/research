PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00101
FIXED ?= $(ROOT)/exp_00102
MIXED ?= $(ROOT)/exp_00107
BASE ?= $(ROOT)/exp_00109/001_absence
SINGLE ?= $(ROOT)/exp_00111/001_single
PRIOR ?= $(ROOT)/exp_00112
EARLY ?= $(ROOT)/exp_00114
OUT ?= $(ROOT)/exp_00116
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1

.PHONY: test data run SG GS score stream verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_prefix_agreement
data:
	$(PYTHON) -Bu ../dev/agreement_text.py "$(TREE)" "$(FIXED)" "$(MIXED)" "$(BASE)" "$(PRIOR)" "$(EARLY)" "$(OUT)"
run: SG GS
SG GS: test data
	$(PYTHON) -Bu ../dev/agreement_forecasts.py "$(FIXED)" "$(BASE)" "$(SINGLE)" "$(PRIOR)" "$(OUT)" $@
score:
	$(PYTHON) -Bu ../dev/prefix_agreement.py "$(PRIOR)" "$(EARLY)" "$(OUT)"
stream:
	$(PYTHON) -Bu ../dev/agreement_stream.py "$(FIXED)" "$(BASE)" "$(SINGLE)" "$(PRIOR)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_agreement.py "$(TREE)" "$(FIXED)" "$(MIXED)" "$(BASE)" "$(SINGLE)" "$(PRIOR)" "$(EARLY)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_agreement.py --compare "$(OUT)" "$(REPEAT)"
page:
	$(PYTHON) -Bu ../dev/agreement_page.py "$(OUT)"
