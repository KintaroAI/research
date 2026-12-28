PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00101
FIXED ?= $(ROOT)/exp_00102
OUT ?= $(ROOT)/exp_00107
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test data run score verify page
test:
	cd ../dev && TREE="$(abspath $(TREE))" $(abspath $(PYTHON)) -B -m unittest -v test_learning_routes
data:
	$(PYTHON) -Bu ../dev/learning_text.py "$(TREE)" "$(FIXED)" "$(OUT)"
run: data
	$(PYTHON) -Bu ../dev/learning_routes.py "$(TREE)" "$(FIXED)" "$(OUT)"
score:
	$(PYTHON) -Bu ../dev/learning_score.py "$(OUT)"
verify: inspect
	$(PYTHON) -Bu ../dev/verify_learning.py "$(TREE)" "$(FIXED)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/learning_page.py "$(OUT)"

.PHONY: compare
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_learning.py --compare "$(OUT)" "$(REPEAT)"

.PHONY: inspect
inspect:
	$(PYTHON) -Bu ../dev/inspect_learning.py "$(OUT)"
