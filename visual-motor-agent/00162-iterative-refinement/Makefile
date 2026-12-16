# Task 00176. make -j4 train, make -j6 score, make tables check media.
ID := 00162
MODULE := refine_wm
TRAIN := Two Quad
FLAGS_Two := --passes 2
FLAGS_Quad := --passes 4
EXITS := TwoFirst QuadFirst QuadSecond
RUN_TwoFirst := Two
RUN_QuadFirst := Quad
RUN_QuadSecond := Quad
PASS_TwoFirst := 1
PASS_QuadFirst := 1
PASS_QuadSecond := 2
ARMS = Eight="$(BASELINE)" Sixteen="$(BASELINE)" $(TRAIN) $(EXITS)
SHOW = Eight="$(BASELINE)" $(TRAIN)
COMPARE := Two:Eight Quad:Eight Two:Sixteen Quad:Sixteen Two:TwoFirst Quad:QuadFirst Quad:QuadSecond QuadSecond:QuadFirst
EXTRA_TESTS := tests/test_refine_wm.py
include ../dev/forecast_train.mk
