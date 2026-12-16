# Task 00182. make -j4 train, make -j4 score, make -j2 probe, make tables check media probe-check.
ID := 00168
MODULE := memory_wm
TRAIN := Carry Recent
FLAGS_Carry := --memory carry
FLAGS_Recent := --memory recent
LENGTH := 120000
SAVE := 10000
STEPS := 10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 110000 120000
SINGLE ?= $(DATA)/exp_00165
ARMS = Single="$(SINGLE)" $(TRAIN)
SHOW = $(ARMS) --steps $(wordlist 7,12,$(STEPS))
COMPARE := Carry:Recent Carry:Single Recent:Single
EXTRA_TESTS := tests/test_memory*.py
include ../dev/forecast_train.mk

.PHONY: probe probe_s1 probe_s2
probe: probe_s1 probe_s2
	cd $(DEV) && $(CPU) memory_probe.py --out "$(OUT)" --single "$(SINGLE)" --summary > "$(OUT)/probe.md"
probe_s1 probe_s2:
	@cd $(DEV) && { $(CPU) memory_probe.py --out "$(OUT)" --single "$(SINGLE)" --seed $(SEED) \
		$(if $(filter 1,$(FOLLOW)),--follow) > "$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(OUT)/$@.status"; exit $$rc; }

.PHONY: probe-check
probe-check:
	cd $(DEV) && $(CPU) memory_check.py "$(OUT)"
