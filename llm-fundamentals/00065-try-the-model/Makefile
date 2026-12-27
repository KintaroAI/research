PYTHON ?= ../dev/venv/bin/python
NODE ?= node
ROOT ?= $(HOME)/data/research/llm-fundamentals
LEARNERS ?= $(ROOT)/exp_00053
PROBES ?= $(ROOT)/exp_00054
TREE ?= $(ROOT)/exp_00059
OUT ?= $(ROOT)/exp_00065
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export OPENBLAS_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 3
.PHONY: test run page verify
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_try_model
	$(NODE) ../dev/test_try_model.js
run page verify:
	$(PYTHON) -B ../dev/try_model.py $@ --learners "$(LEARNERS)" --probes "$(PROBES)" --tree "$(TREE)" --out "$(OUT)" --node "$(NODE)"
.PHONY: browser
browser:
	$(NODE) ../dev/test_try_model_browser.js "$(OUT)/comparison.html"
