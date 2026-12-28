PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SOURCE ?= $(ROOT)/exp_00098
CONTROL ?= $(ROOT)/exp_00100
MATCH ?= $(ROOT)/exp_00106
OUT ?= $(ROOT)/exp_00108
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run diagnostic verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_access_backup test_backup_patience test_earlier_checks test_every_vote
run: test
	$(PYTHON) -Bu ../dev/every_vote.py --source "$(SOURCE)" --control "$(CONTROL)" --match "$(MATCH)" --out "$(OUT)"
diagnostic:
	$(PYTHON) -Bu ../dev/vote_hindsight.py --source "$(SOURCE)" --out "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_every_vote.py --source "$(SOURCE)" --control "$(CONTROL)" --match "$(MATCH)" --out "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/every_vote_page.py "$(OUT)"
