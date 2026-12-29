PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00222/001_budget
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F190 ?= $(DATA)/exp_00190/001_message
F191 ?= $(DATA)/exp_00191/001_recipient
F194 ?= $(DATA)/exp_00194/001_pair
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F198 ?= $(DATA)/exp_00198/001_recursive
F200 ?= $(DATA)/exp_00200/001_history
F204 ?= $(DATA)/exp_00204/001_query
F218 ?= $(DATA)/exp_00218/001_detail
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F190)" "$(F191)" "$(F194)" "$(F158)" "$(F195)" "$(F198)" "$(F200)" "$(F204)" "$(F218)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" timeout 480 $(PYTHON) -B ../dev/test_summary_budget.py
preflight run verify:
	timeout 480 $(PYTHON) -Bu ../dev/summary_budget.py $@ $(INPUTS)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 480 $(PYTHON) -B ../dev/audit222.py "$(OUT)" "$(F158)" "$(F204)" "$(F218)"
