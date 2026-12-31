"""An append-only AVL index of (address, time) pairs for causal recall."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class _Node:
    entry: tuple
    left: _Node | None = None
    right: _Node | None = None
    height: int = 1

    def refresh(self):
        self.height = 1 + max(_height(self.left), _height(self.right))


def _height(node):
    return node.height if node else 0


class Archive:
    """Use one ordered key type, either integers or fixed-width integer tuples.

    With n writes, space is O(n) and add/before each take O(log(n+1)).
    last_visits counts existing nodes compared on the latest descent.
    rotations counts single rotations over all writes, including both
    parts of a double rotation. Height bookkeeping requires constant
    work per node on the return path.
    """

    def __init__(self):
        self._root = None
        self._latest = None
        self.size = 0
        self.last_visits = 0
        self.rotations = 0

    @property
    def height(self):
        return _height(self._root)

    def _left(self, node):
        top = node.right
        node.right, top.left = top.left, node
        node.refresh()
        top.refresh()
        self.rotations += 1
        return top

    def _right(self, node):
        top = node.left
        node.left, top.right = top.right, node
        node.refresh()
        top.refresh()
        self.rotations += 1
        return top

    def _insert(self, node, entry):
        if node is None:
            return _Node(entry)
        self.last_visits += 1
        if entry < node.entry:
            node.left = self._insert(node.left, entry)
        else:
            node.right = self._insert(node.right, entry)
        node.refresh()
        diff = _height(node.left) - _height(node.right)
        if diff > 1:
            if _height(node.left.right) > _height(node.left.left):
                node.left = self._left(node.left)
            return self._right(node)
        if diff < -1:
            if _height(node.right.left) > _height(node.right.right):
                node.right = self._right(node.right)
            return self._left(node)
        return node

    def add(self, key, stamp):
        """Retain every version, with strictly increasing integer times."""
        self.last_visits = 0
        if type(stamp) is not int or (self._latest is not None and stamp <= self._latest):
            raise ValueError("timestamps must be strictly increasing integers")
        self._root = self._insert(self._root, (key, stamp))
        self._latest = stamp
        self.size += 1

    def before(self, key, cutoff):
        """Latest time for this exact key at or before cutoff, or None."""
        self.last_visits = 0
        target = (key, cutoff)
        node = self._root
        result = None
        while node:
            self.last_visits += 1
            if node.entry > target:
                node = node.left
            else:
                if node.entry[0] == key:
                    result = node.entry[1]
                    if result == cutoff:
                        break
                node = node.right
        return result

    def validate(self):
        """Explicit linear audit outside the operation counters."""
        def check(node, lo, hi):
            if node is None:
                return 0, 0
            assert lo is None or lo < node.entry
            assert hi is None or node.entry < hi
            assert node.entry[1] <= self._latest
            left, nl = check(node.left, lo, node.entry)
            right, nr = check(node.right, node.entry, hi)
            assert abs(left - right) <= 1
            assert node.height == 1 + max(left, right)
            return node.height, 1 + nl + nr

        height, size = check(self._root, None, None)
        assert (height, size) == (self.height, self.size)
        return True
