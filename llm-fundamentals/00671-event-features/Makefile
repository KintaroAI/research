BASE ?= $(HOME)/data/research/llm-fundamentals
INPUT ?= $(BASE)
ROOTS ?= $(BASE)/exp_00668/001_roles
E5 ?= $(BASE)/exp_00612/frozen_e5
OUT ?= $(BASE)/exp_00671/001_features
SPEC=../tasks/00659-event-features.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m event_memory.features $@ "$(ROOTS)" "$(INPUT)" "$(E5)" "$(OUT)" "$(SPEC)"
	$(if $(filter audit,$@),$(PY) -m event_memory.overlap "$(ROOTS)" "$(OUT)")

PAGE ?= $(BASE)/2027-01-02-events/index.html
.PHONY: gallery
gallery:
	mkdir -p "$(dir $(PAGE))"
	$(PY) -m event_memory.gallery "$(BASE)" --config gallery.json --vocab "$(BASE)/exp_00257/001_corpus/pieces.json" --output "$(PAGE)"
