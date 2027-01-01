"""Damage local throwaway copies. Verification must never rewrite or disclose records."""
from pathlib import Path
import tempfile
import unittest

from reading_index import Library
from reading_integrity import verify
from reading_timeline import Notebook


def write(texts, _):
    return [(t,"masked") for t in texts]


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"example.db"
        self.store = Library(self.path,create=True,ignored=["Lily"])
        self.addCleanup(self.store.db.close)
        self.book = Notebook(self.store)

    def populate(self):
        b = self.book
        b.record("Lily","city","Dallas")
        b.record("Lily","city","Dallas")
        b.append("Lily found private tokens.","read")
        b.record("Lily","city","London")
        b.append("private tokens change")
        b.append("the")
        b.record("Lily","city","Vienna")
        b.index()
        b.summarize("one",write,limit=2)
        b.summarize("two",write)

    def test_mixed_readonly(self):
        self.populate()
        before = self.path.read_bytes()
        with Library(self.path,readonly=True) as ro:
            self.assertEqual(verify(ro),dict(verified=True,at=7,passage_count=3,fact_count=4,
                postings=6,pairs=6,paired=3,notes=5,writers=2))
            self.assertFalse(ro.db.in_transaction)
        self.assertEqual(before,self.path.read_bytes())

    def test_small_and_optional_tables(self):
        self.assertEqual(verify(self.store)["at"],0)
        self.book.record("key","field","fact")
        self.assertEqual(verify(self.store)["fact_count"],1)
        self.book.append(" ".join("item"+chr(97+j) for j in range(26)))
        self.assertIsNone(verify(self.store)["paired"])
        self.book.index()
        self.assertEqual(verify(self.store)["pairs"],24*23//2)

    def test_damage(self):
        self.populate()
        db = self.store.db
        changes = [
            "DROP INDEX by_fact",
            "DROP TABLE pair_state",
            "ALTER TABLE notes RENAME COLUMN content TO text",
            "DELETE FROM facts WHERE ordinal=2",
            "UPDATE facts SET stamp=99, passages=95 WHERE ordinal=4",
            "DELETE FROM notes WHERE stamp=1 AND writer='two'",
            "UPDATE notes SET source='private' WHERE stamp=2 AND writer='one'",
            "UPDATE notes SET content=' ' WHERE stamp=3",
            "UPDATE notes SET masked='' WHERE stamp=2",
            "UPDATE events SET width=0 WHERE stamp=1",
            "UPDATE postings SET width=5 WHERE stamp=1",
            "UPDATE postings SET frequency=7 WHERE stamp=2",
            "DELETE FROM postings WHERE stamp=2",
            "UPDATE pair_state SET last=2",
            "DELETE FROM pairs WHERE stamp=2",
            "UPDATE pairs SET frequency=9 WHERE stamp=2",
        ]
        for change in changes:
            with self.subTest(change=change):
                db.execute("BEGIN")
                try:
                    db.execute(change)
                    with self.assertRaises(ValueError) as err:
                        verify(self.store)
                    self.assertNotIn("private",str(err.exception))
                    self.assertTrue(db.in_transaction)
                finally:
                    db.rollback()
        self.assertTrue(verify(self.store)["verified"])

    def test_gaps_in_passages(self):
        for _ in range(3):
            self.book.append("the")
        self.store.db.execute("DELETE FROM events WHERE stamp=2")
        with self.assertRaisesRegex(ValueError,"passage numbers"):
            verify(self.store)
        self.assertFalse(self.store.db.in_transaction)

    def test_invalid_reference(self):
        self.populate()
        db = self.store.db
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("UPDATE notes SET stamp=99 WHERE stamp=3")
        with self.assertRaisesRegex(ValueError,"broken source reference"):
            verify(self.store)

    def test_missing_constraints(self):
        db = self.store.db
        db.execute("DROP TABLE postings")
        db.execute("""CREATE TABLE postings(term TEXT, stamp INTEGER, frequency INTEGER, width INTEGER,
                      PRIMARY KEY(term, stamp)) WITHOUT ROWID""")
        with self.assertRaisesRegex(ValueError,"source constraint"):
            verify(self.store)


class SnapshotTests(unittest.TestCase):
    def test_restart_from_snapshot(self):
        from hashlib import sha256
        from reading_integrity import snapshot
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)/"source.db"
            dest = Path(folder)/"save copy.db"
            with Library(src,create=True,ignored=["Lily"]) as db:
                book = Notebook(db)
                book.index()
                book.append("Lily bought the last copy of the book.","reading")
                book.record("Lily","city","Berlin")
                book.summarize("model",write)
                book.append("The road led through a small town.","reading")
                book.record("Lily","city","London")
                before = [book.status(),book.open(1,note=True),book.history("Lily","city")]
                with db.batch(), self.assertRaisesRegex(ValueError,"transaction"):
                    snapshot(db,dest)
            with Library(src,readonly=True) as db:
                result=snapshot(db,dest)
                with self.assertRaises(FileExistsError):
                    snapshot(db,dest)
            self.assertEqual(result["sha256"],sha256(dest.read_bytes()).hexdigest())
            self.assertEqual(result["at"],4)
            self.assertEqual(result["checks"]["notes"],1)
            self.assertEqual(result["bytes"],dest.stat().st_size)
            self.assertEqual(dest.stat().st_mode & 0o077,0)
            with Library(dest) as db:
                book = Notebook(db)
                self.assertEqual([book.status(),book.open(1,note=True),book.history("Lily","city")],before)
                self.assertEqual(book.summarize("model",write)["added_notes"],1)
                self.assertEqual(book.record("Lily","city","Paris"),5)
            with Library(src,readonly=True) as db:
                self.assertEqual(Notebook(db).status(),before[0])

    def test_invalid_copy_never_published(self):
        from reading_integrity import snapshot
        with tempfile.TemporaryDirectory() as folder:
            src,dest = (Path(folder)/f"{s}.db" for s in ("src","dest"))
            with Library(src,create=True) as db:
                db.append("The road through town")
                side=Path(str(dest)+"-wal")
                side.write_bytes(b"old")
                with self.assertRaises(FileExistsError):
                    snapshot(db,dest)
                self.assertEqual(side.read_bytes(),b"old")
                db.db.execute("UPDATE events SET width=0")
                side.unlink()
                with self.assertRaises(ValueError):
                    snapshot(db,dest)
                self.assertEqual(list(Path(folder).iterdir()),[src])
