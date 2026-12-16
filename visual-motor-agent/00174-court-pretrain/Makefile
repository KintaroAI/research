# Task 00188. Use a fresh OUT. Run train, score, tables, check, media in order.
ID := 00174
MODULE := pretrain_wm
TRAIN := Adapt Freeze
FLAGS_Adapt := --after adapt
FLAGS_Freeze := --after freeze
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Adapt:Freeze Adapt:Eight Freeze:Eight
EXTRA_TESTS := tests/test_pretrain_wm.py
include ../dev/court.mk
