# Task 00185. Use a fresh OUT. Run train, score, tables, check, media in order.
ID := 00171
MODULE := latent_wm
TRAIN := Four Eight Sixteen
BLOCK = $(if $(filter Four,$(ARM)),4,$(if $(filter Eight,$(ARM)),8,16))
WINDOW = $(if $(filter Four,$(ARM)),28,$(if $(filter Eight,$(ARM)),32,40))
ARMS := $(TRAIN)
SHOW = $(ARMS)
COMPARE := Sixteen:Eight Four:Eight
include ../dev/court.mk
