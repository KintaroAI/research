# Task 00190. Use a fresh OUT. Run train, score, tables, check, media in order.
ID := 00176
MODULE := grid_wm
TRAIN := Coarse Fine
FLAGS_Coarse := --grid_size 2
FLAGS_Fine := --grid_size 8
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Coarse:Eight Fine:Eight Fine:Coarse
EXTRA_TESTS := tests/test_grid_wm.py
include ../dev/court.mk
