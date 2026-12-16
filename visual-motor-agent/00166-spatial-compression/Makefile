# Task 00180. make -j4 train, make -j4 score, make tables check media.
ID := 00166
MODULE := grid_wm
TRAIN := Coarse Fine
FLAGS_Coarse := --grid_size 2
FLAGS_Fine := --grid_size 8
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Coarse:Eight Fine:Eight Fine:Coarse
EXTRA_TESTS := tests/test_grid_wm.py
include ../dev/forecast_train.mk
