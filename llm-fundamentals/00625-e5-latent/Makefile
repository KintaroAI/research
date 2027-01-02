BASE ?= $(HOME)/data/research/llm-fundamentals
SHORT ?= $(BASE)/exp_00615/vectors
RUN ?= $(BASE)/exp_00619/001_routing
WORK ?= $(BASE)/exp_00619/training
PRIOR ?= $(BASE)/exp_00621/001_repairs
OUT ?= $(BASE)/exp_00625/001_latent
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00613-e5-latent.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export ROUTE_MODELS=$(RUN)
export REPAIR_MODELS=$(PRIOR)
export MIDDLE_PRIOR=$(PRIOR)
export E5_CACHE=$(SHORT)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
.NOTPARALLEL:
.PHONY: all setup check verify train test open transfer audit page
all: setup check train test open transfer audit page
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_latent e5_memory.test_middle e5_memory.test_repair
check:
	$(PY) -m e5_memory.latent_gate check "$(WORK)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
verify:
	$(PY) -m e5_memory.latent_gate verify "$(WORK)" "$(SOURCES)" "$(OUT)" "$(SPEC)"
train: verify
	$(PY) -u -m e5_memory.latent_fit "$(WORK)" "$(OUT)" "$(SPEC)"
test: verify
	$(PY) -u -m e5_memory.latent_test "$(WORK)" "$(OUT)"
open: verify
	$(PY) -u -m e5_memory.latent_open "$(SOURCES)" "$(OUT)"
transfer: verify
	$(PY) -u -m e5_memory.latent_transfer "$(WORK)" "$(OUT)"
audit:
	$(PY) -u -m e5_memory.latent_audit "$(WORK)" "$(OUT)"
page:
	$(PY) page.py "$(OUT)"
