PYTHON ?= /usr/bin/python3
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00136/001_wake
PRIOR ?= $(ROOT)/exp_00132/001_first_gradual
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run page verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_wake_style
run: test
	$(PYTHON) -B ../dev/wake_style.py "$(PRIOR)" "$(OUT)"
page:
	$(PYTHON) -B ../dev/wake_style_page.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_wake_style.py "$(PRIOR)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -B ../dev/verify_wake_style.py --compare "$(OUT)" "$(REPEAT)"
