PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SRC ?= $(ROOT)/exp_00103
OUT ?= $(ROOT)/exp_00104
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
RUN = $(PYTHON) -Bu ../dev/duet.py "$(SRC)" "$(OUT)"
.PHONY: test train score packets grades verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest discover -v -p 'test_duet*.py'
train:
	$(RUN) train
score:
	$(RUN) score
	$(PYTHON) -Bu ../dev/duet_audit.py "$(SRC)" "$(OUT)"
	$(PYTHON) -Bu ../dev/duet_context.py "$(OUT)"
packets:
	$(PYTHON) -Bu ../dev/duet_read.py "$(OUT)"
grades:
	$(PYTHON) -Bu ../dev/duet_read.py "$(OUT)" --grades
verify:
	$(PYTHON) -Bu ../dev/duet_verify.py "$(SRC)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/duet_page.py "$(OUT)"
.PHONY: history
history:
	$(PYTHON) -Bu ../dev/duet_history.py "$(SRC)" "$(OUT)"
