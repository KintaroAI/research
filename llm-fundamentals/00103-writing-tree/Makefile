PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00103
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
RUN = $(PYTHON) -Bu ../dev/verse.py "$(OUT)"
.PHONY: test data sizes grow write score verify page ratings
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest discover -v -p 'test_verse*.py'
data:
	$(RUN) data
sizes: data
	$(RUN) sizes
grow:
	$(RUN) grow
write:
	$(RUN) write
score:
	$(PYTHON) -Bu ../dev/verse_summary.py "$(OUT)"
	$(PYTHON) -Bu ../dev/verse_metrics.py "$(OUT)"
	$(PYTHON) -Bu ../dev/verse_audit.py "$(OUT)"
	cp rubric.md "$(OUT)/blind/rubric.md"
ratings:
	$(PYTHON) -Bu ../dev/verse_metrics.py "$(OUT)" --ratings
verify:
	$(PYTHON) -Bu ../dev/verse_verify.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/verse_page.py "$(OUT)"
.PHONY: match match_scores
match:
	$(PYTHON) -Bu ../dev/verse_match.py "$(OUT)"
match_scores:
	$(PYTHON) -Bu ../dev/verse_match.py "$(OUT)" --grade
