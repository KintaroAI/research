BASE ?= $(HOME)/data/research/llm-fundamentals
PRIOR ?= $(BASE)/exp_00674/001_confirm
INPUT ?= $(BASE)
E5 ?= $(BASE)/exp_00612/frozen_e5
OUT ?= $(BASE)/exp_00677/001_spacing
SPEC=../tasks/00665-event-spacing.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m event_memory.spacing $@ "$(PRIOR)" "$(INPUT)" "$(E5)" "$(OUT)" "$(SPEC)"
	$(if $(filter audit,$@),$(PY) -m event_memory.spacing_audit "$(OUT)")
	$(if $(filter audit,$@),$(PY) -m event_memory.competition "$(OUT)")
PAGE ?= $(BASE)/2027-01-02-events/spacing.html
.PHONY: gallery
gallery:
	mkdir -p "$(dir $(PAGE))"
	$(PY) -m event_memory.spacing_page "$(OUT)" "$(INPUT)/exp_00257/001_corpus/pieces.json" "$(PAGE)"
