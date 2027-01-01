PYTHON ?= ../dev/venv/bin/python
MODEL ?= /tmp/frozen590/Qwen2.5-3B-Instruct
DATA ?= $(HOME)/data/research/llm-fundamentals
SRC ?= $(DATA)
CORPUS ?= ../dev/data/tinystories/TinyStories_all_data
OUT ?= $(DATA)/exp_00610/001_pickup
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OMP_NUM_THREADS := 3
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
.PHONY: fetch test pilot run verify
fetch:
	$(PYTHON) -Bu ../dev/memory_fetch.py "$(MODEL)"
test:
	cd ../dev && $(PYTHON) -B -m unittest test_reading_index test_reading_cases test_reading_cli test_reading_notes test_reading_book test_pickup test_reading_timeline test_reading_context test_reading_integrity
pilot run verify:
	timeout 11000 $(PYTHON) -Bu ../dev/memory_pickup.py $@ "$(MODEL)" "$(SRC)" "$(CORPUS)" "$(OUT)"
.PHONY: audit
audit:
	$(PYTHON) -Bu ../dev/pickup_audit.py "$(SRC)" "$(CORPUS)" "$(OUT)" "$(MODEL)" $(AUDIT_FLAGS)

.PHONY: notebook
SPLIT ?= run
BOOK ?= $(OUT)/$(SPLIT)/notebook.db
notebook:
	$(PYTHON) -Bu ../dev/pickup_notebook.py "$(OUT)/$(SPLIT)" "$(BOOK)"

.PHONY: page
HTML ?= $(HOME)/data/research/2027-01-01-continuous/pickup.html
page:
	$(PYTHON) -Bu ../dev/pickup_page.py "$(OUT)/$(SPLIT)" "$(HTML)"
.PHONY: browser
browser: page
	node view_test.cjs "$(HTML)" "$(OUT)/$(SPLIT)"

.PHONY: live-pilot live-run live-verify diagnostics
live-pilot live-run live-verify:
	timeout 3000 $(PYTHON) -Bu ../dev/pickup_live.py $(patsubst live-%,%,$@) "$(OUT)" "$(MODEL)"
diagnostics:
	$(PYTHON) -B ../dev/pickup_diagnostics.py "$(OUT)/$(SPLIT)"

.PHONY: overview
PAGES ?= $(HOME)/data/research/2027-01-01-continuous
overview:
	python3 -B ../dev/continuous_overview.py "$(OUT)" "$(PAGES)"

.PHONY: overview-browser
overview-browser: overview
	node overview_test.cjs "$(PAGES)"

.PHONY: writer-pilot writer-prefix writer-run
writer-pilot writer-prefix writer-run:
	$(PYTHON) -Bu ../dev/pickup_writer.py $(patsubst writer-%,%,$@) "$(OUT)" "$(MODEL)"

.PHONY: live-diff
live-diff:
	$(PYTHON) -B ../dev/pickup_live_diff.py "$(OUT)/$(SPLIT)" "$(MODEL)" >"$(OUT)/$(SPLIT)/live/diff.json"

.PHONY: restore-pilot restore-run
restore-pilot restore-run:
	$(PYTHON) -Bu ../dev/pickup_restore.py $(patsubst restore-%,%,$@) "$(OUT)" "$(MODEL)"

.PHONY: browse
browse:
	$(PYTHON) -B ../dev/pickup_browse.py "$(OUT)/$(SPLIT)" >"$(OUT)/$(SPLIT)/browse.json"

.PHONY: groups-pilot groups-run
groups-pilot groups-run:
	$(PYTHON) -Bu ../dev/pickup_groups.py $(patsubst groups-%,%,$@) "$(OUT)" "$(MODEL)"

.PHONY: collection
collection:
	python3 -Bu ../dev/continuous_release.py "$(DATA)" "$(OUT)" "$(CORPUS)" "$(MODEL)" "$(PAGES)"

.PHONY: overlap-pilot
overlap-pilot:
	timeout 800 $(PYTHON) -Bu ../dev/pickup_overlap.py "$(OUT)/pilot" "$(MODEL)"

.PHONY: portable-live
portable-live:
	timeout 1800 $(PYTHON) -Bu ../dev/pickup_portable.py "$(OUT)" "$(MODEL)" "$(PAGES)"
