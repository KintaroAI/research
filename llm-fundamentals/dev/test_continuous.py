import random
from pathlib import Path
import tempfile
import unittest

from continuous import Journal


class JournalTest(unittest.TestCase):
    def test_updates(self):
        store = Journal()
        key = ("user", "schedule")
        for value in ("old", "new", "new", "other", "new"):
            store.append(key, [value], "s", "test", "report" if store.clock >= 2 else "update")
        self.assertEqual(store.read(key, 0).status, "missing")
        self.assertEqual(store.read(key, 1).value, ("old",))
        self.assertEqual(store.read(key, 2).value, ("new",))
        self.assertEqual(store.read(key, 3).stamps, (3,))
        self.assertEqual(store.read(key).stamps, (3, 4))
        self.assertEqual(store.read(key).status, "conflict")
        store.append(key, ["renew"], "s", "test")
        self.assertEqual(store.read(key).value, ("renew",))
        self.assertEqual(store.read(key, 5).status, "conflict")
        for bad in [-1, 7, True]:
            with self.assertRaises(ValueError):
                store.read(key, bad)

    def test_restart(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "journal"
            with Journal(path) as j:
                j.append(["red"], ["Sam"], "one\nline", "writer")
                with self.assertRaises(BlockingIOError):
                    Journal(path)
                with self.assertRaises(ValueError):
                    j.append("bad", ["fine"], "ignored", "writer")
                j.sync()
            with self.assertRaises(ValueError):
                j.append(["x"], ["a"], "never", "writer")
            with Journal(path) as j:
                self.assertEqual(j.source(1).text, "one\nline")
                j.append(["red"], ["李"], "second", "writer")
            with Journal(path, readonly=True) as j:
                self.assertEqual(j.read(["red"]).value, ("李",))
                self.assertEqual(j.bytes, path.stat().st_size)
                with self.assertRaises(ValueError):
                    j.append(["x"], ["a"], "never", "writer")
            lines = path.read_bytes().splitlines(True)
            for corrupt in (b"".join(lines[::-1]), lines[0] + lines[0], lines[0][:-1], b"[]\n"):
                path.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    Journal(path)

    def test_many(self):
        rng = random.Random(603)
        j, log = Journal(), []
        for i in range(3000):
            symbol = str(rng.randrange(31))
            log.append(symbol)
            j.append([symbol], [str(i)], "text", "writer")
            cutoff = rng.randrange(i + 2)
            found = j.read([symbol], cutoff)
            expected = next((k for k in range(cutoff - 1, -1, -1) if log[k] == symbol), None)
            self.assertEqual(found.value, () if expected is None else (str(expected),))
            self.assertLessEqual(found.visits, j.index.height)
        self.assertTrue(j.index.validate())
