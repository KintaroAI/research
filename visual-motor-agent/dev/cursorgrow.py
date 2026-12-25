"""Task 00450. Extend only the vm-00432 Ramp demonstration arm."""
from cursorfork import PARENT
from cursorstretch import PLAY
from cursorstretch_examples import SEED
from deepgrowth import WIDTH, PREFIX

START, END = 500000, 1000000
TICKS = tuple(START+t for t in PLAY)
AUDIT = (START, START+1, START+20, 550000, 750000, END-1, END)
READOUT = (START, END)
MEAN = .571546
