# Task 00178. make -j4 train, make -j4 score, make tables check media.
ID := 00164
MODULE := pretrain_wm
TRAIN := Adapt Freeze
FLAGS_Adapt := --after adapt
FLAGS_Freeze := --after freeze
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Adapt:Freeze Adapt:Eight Freeze:Eight
EXTRA_TESTS := tests/test_pretrain_wm.py
include ../dev/forecast_train.mk
