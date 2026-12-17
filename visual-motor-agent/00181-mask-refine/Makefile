ID := 00181
TRAIN := Quad MaskQuad
MODEL_Quad := refine_wm
MODEL_MaskQuad := mask_refine
FLAGS_Quad := --passes 4
EXITS := QuadFirst MaskQuadFirst
RUN_QuadFirst := Quad
RUN_MaskQuadFirst := MaskQuad
PASS_QuadFirst := 1
PASS_MaskQuadFirst := 1
LENGTH := 240000
SAVE := 10000
STEPS := 20000 40000 60000 80000 100000 120000 140000 160000 180000 200000 220000 240000
EXTRA_TESTS := tests/test_refine_wm.py tests/test_regular_wm.py
include ../dev/rollout.mk
