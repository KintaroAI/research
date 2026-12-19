# Task 00212. From 00196-returns, use make -f ../dev/returns_familiarity.mk.
include Makefile
SUPPLEMENT ?= $(DEST)
CASES := $(addprefix probe_,$(TAPES))
.PHONY: probes $(CASES) summarize
probes: $(CASES)
$(CASES):
	cd $(DEV) && $(CPU) returns_familiarity.py --out "$(DEST)" --dest "$(abspath $(SUPPLEMENT))" \
	    --domain $(word 2,$(LABEL)) --seed $(patsubst s%,%,$(word 3,$(LABEL)))
summarize:
	cd $(DEV) && $(CPU) returns_familiarity_summary.py --out "$(abspath $(SUPPLEMENT))" \
	    > "$(abspath $(SUPPLEMENT))/familiarity/table.md.tmp" && \
	    mv "$(abspath $(SUPPLEMENT))/familiarity/table.md.tmp" "$(abspath $(SUPPLEMENT))/familiarity/table.md"
