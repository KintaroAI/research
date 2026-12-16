# Task 00177. make -j4 train, make -j4 score, make tables check media.
ID := 00163
MODULE := decoder_wm
TRAIN := Change Repeat
FLAGS_Change := --target change
FLAGS_Repeat := --target repeat
ARMS = Eight="$(BASELINE)" $(TRAIN)
SHOW = $(ARMS)
COMPARE := Change:Repeat Change:Eight Repeat:Eight
EXTRA_TESTS := tests/test_decoder_wm.py
include ../dev/forecast_train.mk
