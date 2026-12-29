PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00162/001_landmarks
CACHE ?= /tmp/tinystories-f146
F156 ?= $(DATA)/exp_00156/001_stories
F158 ?= $(DATA)/exp_00158/001_names
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
ARGS = "$(OUT)" "$(CACHE)" "$(F156)" "$(F158)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_landmarks.py
preflight:
	$(PYTHON) -Bu ../dev/name_landmarks.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/name_landmarks.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/name_landmarks.py verify $(ARGS)

.PHONY: page
page:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/landmark_page.py "$(OUT)" "$(F158)"
