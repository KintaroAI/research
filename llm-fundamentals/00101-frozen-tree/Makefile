PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
OUT ?= $(ROOT)/exp_00101
BOOK ?= $(OUT)/pg100.txt
SG_GPU ?= 0
GS_GPU ?= 1
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test data run SG GS score verify page
test:
	cd ../dev && F64_BASE="$(abspath $(BASE))" CUDA_VISIBLE_DEVICES=$(SG_GPU) $(abspath $(PYTHON)) -B -m unittest -v test_frozen_tree
$(BOOK):
	mkdir -p "$(@D)"
	curl -fsSL https://www.gutenberg.org/cache/epub/100/pg100.txt -o "$@"
data: $(BOOK)
	$(PYTHON) -Bu ../dev/tree_text.py --book "$(BOOK)" --out "$(OUT)"
run: SG GS
SG GS: data
	CUDA_VISIBLE_DEVICES=$($@_GPU) $(PYTHON) -Bu ../dev/frozen_tree.py --base "$(BASE)" --order $@ --out "$(OUT)"
score:
	$(PYTHON) -Bu ../dev/tree_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_tree.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/tree_page.py "$(OUT)"
.PHONY: confirm
confirm:
	CUDA_VISIBLE_DEVICES=$(SG_GPU) $(PYTHON) -Bu ../dev/check_tree_gpu.py "$(OUT)" SG
	CUDA_VISIBLE_DEVICES=$(GS_GPU) $(PYTHON) -Bu ../dev/check_tree_gpu.py "$(OUT)" GS
