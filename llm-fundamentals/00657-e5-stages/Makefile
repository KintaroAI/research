BASE ?= $(HOME)/data/research/llm-fundamentals
SHORT ?= $(BASE)/exp_00615/vectors
RUN ?= $(BASE)/exp_00619/001_routing
WORK ?= $(BASE)/exp_00619/training
PRIOR ?= $(BASE)/exp_00621/001_repairs
LATENT ?= $(BASE)/exp_00625/001_latent
OUT ?= $(BASE)/exp_00657/001_stages
SOURCES ?= $(HOME)/data/research/memory-eval/sources
SPEC=../tasks/00645-e5-stages.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export ROUTE_MODELS=$(RUN)
export REPAIR_MODELS=$(PRIOR)
export MIDDLE_PRIOR=$(PRIOR)
export E5_CACHE=$(SHORT)
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -B
.NOTPARALLEL:
.PHONY: all setup check verify test audit
all: setup check test audit
setup:
	$(PY) ../../memory-eval check --sources "$(SOURCES)"
	$(PY) -m unittest e5_memory.test_stages e5_memory.test_latent
check:
	mkdir -p "$(OUT)"
	$(PY) -u -m e5_memory.stage_articles gate "$(WORK)" "$(LATENT)" "$(OUT)"
	$(PY) -u -m e5_memory.stage_open gate "$(SOURCES)" "$(LATENT)" "$(OUT)"
	$(PY) -u -m e5_memory.stage_gate check "$(OUT)" "$(SPEC)"
verify:
	$(PY) -u -m e5_memory.stage_gate verify "$(OUT)" "$(SPEC)"
test: verify
	$(PY) -u -m e5_memory.stage_articles test "$(WORK)" "$(LATENT)" "$(OUT)"
	$(PY) -u -m e5_memory.stage_open test "$(SOURCES)" "$(LATENT)" "$(OUT)"
audit: verify
	$(PY) -u -m e5_memory.stage_validation "$(WORK)" "$(LATENT)" "$(OUT)"
	$(PY) -u -m e5_memory.stage_score "$(WORK)" "$(LATENT)" "$(OUT)"
