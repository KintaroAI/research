BASE ?= $(HOME)/data/research/llm-fundamentals
INPUT ?= $(BASE)
ROOTS ?= $(BASE)/exp_00668/001_roles
E5 ?= $(BASE)/exp_00612/frozen_e5
POINTER ?= $(BASE)/exp_00672/001_pointer
OUT ?= $(BASE)/exp_00673/001_fusion
SPEC=../tasks/00661-event-fusion.json
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH=$(abspath ../dev)
PY=../dev/venv/bin/python -Bu
.NOTPARALLEL:
.PHONY: all check fit audit
all: check fit audit
check fit audit:
	$(PY) -m event_memory.fusion $@ "$(ROOTS)" "$(INPUT)" "$(E5)" "$(POINTER)" "$(OUT)" "$(SPEC)"
PAGE ?= $(BASE)/2027-01-02-events/index.html
.PHONY: gallery
gallery:
	mkdir -p "$(dir $(PAGE))"
	$(PY) -m event_memory.gallery "$(BASE)" --config gallery.json --vocab "$(BASE)/exp_00257/001_corpus/pieces.json" --output "$(PAGE)"
