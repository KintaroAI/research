include ../dev/cadence.mk

IMAGES ?= $(DEST)/images
VIEWS := Live H1000 H7000 H20000 H100000
SCORES := $(foreach run,$(RUNS),$(addprefix score_$(run)_,$(VIEWS) $(if $(filter Short_%,$(run)),Reward Control)))
ARGS = --out "$(DEST)" --mixed "$(abspath $(MIXED))"

.PHONY: check-tapes score $(SCORES) tables check-training check media test
check-tapes:
	cd $(DEV) && $(CPU) cadence_check.py --out "$(DEST)" --previous "$(abspath $(PREVIOUS))" --tapes-only

score: $(SCORES)
$(SCORES):
	@cd $(DEV) && { $(CPU) cadence_eval.py $(ARGS) --arm $(word 2,$(LABEL)) --seed $(patsubst s%,%,$(word 3,$(LABEL))) \
	    --view $(word 4,$(LABEL)) $(if $(filter 1,$(FOLLOW)),--follow) > "$(DEST)/$@.log" 2>&1; \
	    rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) cadence_eval.py $(ARGS) --summary > "$(DEST)/tables.md.tmp" && mv "$(DEST)/tables.md.tmp" "$(DEST)/tables.md"

check-training:
	cd $(DEV) && $(CPU) cadence_check.py --out "$(DEST)" --previous "$(abspath $(PREVIOUS))"

check: check-training
	cd $(DEV) && $(CPU) cadence_recount.py $(ARGS)

media:
	cd $(DEV) && $(CPU) cadence_media.py $(ARGS) --images "$(abspath $(IMAGES))"

test:
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cadence*.py

.PHONY: activity
activity:
	cd $(DEV) && $(CPU) cadence_activity.py $(ARGS)
