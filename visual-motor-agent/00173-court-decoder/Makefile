# Task 00187. Use a fresh OUT. Run train, score, tables, check, media in order.
ID := 00173
MODULE := decoder_wm
TRAIN := Change Repeat
FLAGS_Change := --target change
FLAGS_Repeat := --target repeat
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Change:Repeat Change:Eight Repeat:Eight
EXTRA_TESTS := tests/test_decoder_wm.py
include ../dev/court.mk
