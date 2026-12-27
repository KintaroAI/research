PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
SOURCE ?= $(ROOT)/exp_00101
OUT ?= $(ROOT)/exp_00102
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test data run SG GS score verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_flexible_routing
data:
	$(PYTHON) -Bu ../dev/flexible_text.py "$(SOURCE)" "$(OUT)"
run: SG GS
SG GS: data
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/flexible_routing.py "$(BASE)" "$(SOURCE)" "$(OUT)" $@
score:
	$(PYTHON) -Bu ../dev/flexible_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_flexible.py "$(SOURCE)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/flexible_page.py "$(OUT)"
