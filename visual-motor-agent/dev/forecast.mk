# Common readings from vm-00161. Each CPU worker follows one run at one exit.
# EXITS holds extra labels whose RUN_<label> and PASS_<label> select an earlier exit.
STEPS ?= 5000 10000 15000 20000 25000 30000 35000 40000 45000 50000 55000 60000
LABELS := $(RUNS) $(foreach arm,$(EXITS),$(arm)_s1 $(arm)_s2)
SCORES := $(addprefix score_,$(LABELS))
LABEL = $(patsubst score_%,%,$@)
ARM = $(firstword $(subst _s, ,$(LABEL)))
RUN = $(if $(RUN_$(ARM)),$(RUN_$(ARM))_s$(SEED),$(LABEL))
READ = --out "$(OUT)" --arms $(ARMS) --compare $(COMPARE) --steps $(STEPS)

.PHONY: score $(SCORES) tables check media test
score: $(SCORES)
$(SCORES):
	@mkdir -p "$(OUT)"
	@cd $(DEV) && { $(CPU) forecast_eval.py --out "$(OUT)" --run $(RUN) --label $(LABEL) \
		--steps $(STEPS) --module $(MODULE) --device cpu --reference "$(BW)" \
		$(if $(PASS_$(ARM)),--passes $(PASS_$(ARM))) $(if $(filter 1,$(FOLLOW)),--follow) \
		> "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) forecast_tables.py $(READ) > "$(OUT)/tables.md.tmp" && mv "$(OUT)/tables.md.tmp" "$(OUT)/tables.md"

check:
	cd $(DEV) && $(CPU) forecast_check.py $(READ) --archive "$(DATA)"

media:
	cd $(DEV) && $(CPU) forecast_media.py --out "$(OUT)" --arms $(SHOW) --images "$(IMAGES)"

test:
	$(MAKE) -C ../00156-video-prediction test
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_forecast*.py $(EXTRA_TESTS)
