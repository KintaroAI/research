PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
FIXED ?= $(ROOT)/exp_00102
BASE ?= $(ROOT)/exp_00109/001_absence
UP ?= $(ROOT)/exp_00113/001_return
OUT ?= $(ROOT)/exp_00118/001_frozen
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 6

.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_frozen_alarms test_verify_frozen_alarms
run: test
	$(PYTHON) -Bu ../dev/frozen_alarms.py "$(FIXED)" "$(BASE)" "$(UP)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_frozen_alarms.py "$(FIXED)" "$(BASE)" "$(UP)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_frozen_alarms.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
page:
	$(PYTHON) -Bu ../dev/frozen_alarm_page.py "$(OUT)"
