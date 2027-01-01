"""Drive the installed command from a separate directory, one process per action."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

COMMAND=Path(__file__).resolve().parents[2]/"memory"


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cwd=Path(folder.name)

    def call(self,*args,body=None,ok=True,plain=False):
        cmd=[str(COMMAND),"test notes.db"]
        if not plain:
            cmd.append("--json")
        p=subprocess.run(cmd+list(args),cwd=self.cwd,text=True,input=body,capture_output=True)
        if not ok:
            self.assertNotEqual(p.returncode,0)
            self.assertNotIn("Traceback",p.stderr)
            return
        self.assertEqual(p.returncode,0,p.stderr)
        return p.stdout if plain else json.loads(p.stdout)

    def test_one_stream(self):
        self.assertEqual(self.call("init")["at"],0)
        self.call("init",ok=False)
        self.assertEqual(self.call("add","-","--label","book",body="The stone bridge crossed a river.")["added"],1)
        clue="Which river did they cross?"
        old=self.call("search",clue)
        self.call("add","Pick up coffee beans","--label","shopping")
        self.call("add","The river ran low.","--label","book")
        self.assertEqual(self.call("search",clue,"--at","1"),old)
        self.assertEqual(self.call("open","1")["passages"],old["passages"])
        self.assertEqual([r["stamp"] for r in self.call("recent","--label","book")["passages"]],[3,1])
        self.assertIn("coffee beans",self.call("search","coffee",plain=True))
        self.assertEqual(self.call("search",clue,"--label","shopping")["passages"],[])
        self.call("open","3","--at","1",ok=False)
        self.call("recent","--at","4",ok=False)
        self.call("add","-",body="a"*8193,ok=False)
        self.assertEqual(self.call("recent")["at"],3)

    def test_missing(self):
        self.call("search","example",ok=False)
        self.assertFalse((self.cwd/"test notes.db").exists())

    def test_console_roundtrip(self):
        self.call("init")
        def run(lines,*flags):
            return subprocess.run([COMMAND,"test notes.db","console",*flags],cwd=self.cwd,text=True,
                                  input="\n".join(lines),capture_output=True,check=True)
        logged = run(['add --label reading "Lily is fishing."','fact Lily city Boston',
                      'help resume','add -','unknown command','add "bad quote',
                      '["resume","The fishing boat.","--label","reading"]',
                      'lookup Lily city','exit','fact Lily city London'])
        self.assertIn("--reopen",logged.stdout)
        self.assertIn("Lily is fishing.",logged.stdout)
        self.assertIn("Boston",logged.stdout)
        self.assertEqual(logged.stderr.count("Could not complete"),3)
        original = (self.cwd/"test notes.db").read_bytes()
        readonly=run(["add hello","fact Lily city Paris","index","summarize","history Lily city"],
                     "--read-only","--model","absent")
        self.assertIn("Boston",readonly.stdout)
        self.assertEqual(readonly.stderr.count("read-only notebook"),4)
        self.assertEqual((self.cwd/"test notes.db").read_bytes(),original)
        self.assertEqual(self.call("status")["at"],2)

    def test_demo_console_is_temporary(self):
        run = subprocess.run([COMMAND,"--demo","--console"],text=True,cwd=self.cwd,
                             capture_output=True,input='fact Lily city Paris\nhistory Lily city\n',check=True)
        self.assertIn("discarded on exit",run.stdout)
        self.assertIn("#7",run.stdout)
        self.assertIn("Paris",run.stdout)
        self.assertEqual(list(self.cwd.iterdir()),[])
