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
.PHONY: all setup data check train score verify analyze page
all: setup data check train score verify analyze page
setup:
	$(EVAL) check --sources "$(SOURCES)"
data:
	$(PY) -m e5_memory.route_data "$(SQUAD)" "$(MODEL)" "$(SHORT)" "$(WORK)" --sources "$(SOURCES)"
