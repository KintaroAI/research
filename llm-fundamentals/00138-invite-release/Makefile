PYTHON ?= /usr/bin/python3
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00138/001_release
PRIOR ?= $(ROOT)/exp_00135/001_arrivals
ROUSE ?= $(ROOT)/exp_00137/001_rouse
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run page verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_wake_style test_invite_release
run: test
	$(PYTHON) -B ../dev/invite_release.py "$(PRIOR)" "$(OUT)"
page:
	$(PYTHON) -B ../dev/release_page.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_invite_release.py "$(PRIOR)" "$(ROUSE)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -B ../dev/verify_invite_release.py --compare "$(OUT)" "$(REPEAT)"
