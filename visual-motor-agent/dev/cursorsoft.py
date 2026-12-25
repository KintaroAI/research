"""Task 00449. One fixed, mild sampling temperature after the normal visit penalty."""
from cursorfork import PARENT
from ratecontrol_check import verified
from cursorblock_world import TICKS, AUDIT

ARMS = ("Greedy", "Mild")
END = 100000
AGE = 500000
START = 1000000
PULSE = 20
TEMP = .01
SEED = 44901
TAPES = 4

# Bind the exact matched inputs and greedy comparisons used in the frozen pilot.
GRID = {
    "Ramp/grid/inputs.npz": "84e8cd503b85558e5a2842434b796e2d158861f6b787184c1ba926a3a891f509",
    "Ramp/grid/carry_off.npz": "b91418771e82c99c74c0ab04e64a1ad0ee347e9eedbacae740cae6ea4e8a244b",
    "Ramp/grid/carry_on.npz": "37158e36f1714c0764453151813c27f0038689195020547af02783746e96d6df",
    "Mean/grid/inputs.npz": "dc93b4b4634f4bb864d421af1a990831b6c2caf2bdce7d56f5a898a8ebb0808b",
    "Mean/grid/carry_off.npz": "95acbe8b5734ed765962279933f21c78b6bf19a58e6e0af45f505d2f1da78d0e",
    "Mean/grid/carry_on.npz": "fdb75c1fbf8cdf75547eded8092b381b2d3d6057af3f55168f707f264b8b0b20",
}


def reference(fork, key):
    return verified(fork, GRID, str(key))
