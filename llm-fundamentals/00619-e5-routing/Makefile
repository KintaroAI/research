BASE ?= $(HOME)/data/research/llm-fundamentals
ROOT ?= $(BASE)/exp_00619
MODEL ?= $(BASE)/exp_00612/frozen_e5
SHORT ?= $(BASE)/exp_00615/vectors
REF ?= $(BASE)/exp_00618/001_octets
WORK ?= $(ROOT)/training
OUT ?= $(ROOT)/001_routing
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SQUAD ?= $(ROOT)/train-v1.1.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export E5_CACHE=$(SHORT)
export ROUTE_MODELS=$(OUT)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
EVAL=$(PY) ../../memory-eval
ARMS=$(foreach name,octets route_b route_c route_d0 route_d,--system ../dev/e5_memory/$(name).py)
.NOTPARALLEL:
.PHONY: all setup data check train transfer score verify analyze boundaries page
all: setup data check train transfer score verify analyze boundaries page
setup:
	$(PY) -m unittest e5_memory.test_routing
	$(EVAL) check --sources "$(SOURCES)"
data:
	$(PY) -m e5_memory.route_data "$(SQUAD)" "$(MODEL)" "$(SHORT)" "$(WORK)" --sources "$(SOURCES)"
SPEC=../tasks/00607-e5-routing.json
export CUBLAS_WORKSPACE_CONFIG=:4096:8
check:
	$(PY) -m e5_memory.route_check "$(WORK)" "$(SOURCES)" "$(REF)" "$(OUT)" "$(SPEC)"
train:
	$(PY) -m e5_memory.route_gate "$(WORK)" "$(OUT)" "$(SPEC)"
	$(PY) -m e5_memory.route_learn "$(WORK)" "$(OUT)"
score:
	$(EVAL) run local --sizes 16,256,4096 $(ARMS) --out "$(OUT)/local"
	$(EVAL) run mqar --sizes 16,256,4096 $(ARMS) --reader ../dev/memory_eval/example.py --out "$(OUT)/copy"
	$(EVAL) run nolima-fixed --data "$(SOURCES)/nolima" $(ARMS) --out "$(OUT)/fixed"
	$(EVAL) run public --data "$(SOURCES)" $(ARMS) --out "$(OUT)/public"
verify:
	$(PY) -m e5_memory.verify_route "$(OUT)" "$(SOURCES)" "$(SHORT)" "$(REF)"
analyze:
	$(PY) analysis.py "$(OUT)" "$(SOURCES)"
boundaries:
	$(PY) boundaries.py "$(OUT)" "$(SOURCES)" "$(SHORT)"
page:
	$(PY) training_page.py "$(OUT)"
	$(PY) page.py "$(OUT)"
transfer:
	$(PY) -m e5_memory.route_transfer "$(WORK)" "$(OUT)"
	$(PY) -m e5_memory.verify_transfer "$(WORK)" "$(OUT)"
	$(PY) depth.py "$(WORK)" "$(OUT)"
