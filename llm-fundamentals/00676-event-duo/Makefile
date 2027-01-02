BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00674/001_confirm
INPUT ?= $(BASE)
E5 ?= $(BASE)/exp_00612/frozen_e5
OUT ?= $(BASE)/exp_00676/001_duo
SPEC=../tasks/00664-event-duo.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m event_memory.duo $@ "$(PRIOR)" "$(INPUT)" "$(E5)" "$(OUT)" "$(SPEC)"
	$(if $(filter audit,$@),$(PY) -m event_memory.duo_audit "$(PRIOR)" "$(OUT)")
PAGE ?= $(BASE)/2027-01-02-events/pairs.html
.PHONY: gallery
gallery:
	mkdir -p "$(dir $(PAGE))"
	$(PY) -m event_memory.duo_page "$(OUT)" "$(INPUT)/exp_00257/001_corpus/pieces.json" "$(PAGE)"
