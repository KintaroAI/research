import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from research_lab import campaign, runner, vision
from research_lab.preflight import Requirement, assess


class GateTests(unittest.TestCase):
    def test_invalid_evidence(self):
        rules = [Requirement("accuracy", "old", ">=", .9, 100, "skill must exist")]
        for value in [(None, None), (float("nan"), 200), (True, 200), (.89, 100), (1., 99)]:
            self.assertFalse(assess("test", rules, {("accuracy", "old"): value})["passed"])
        self.assertFalse(assess("test", rules, {})["passed"])
        with self.assertRaises(ValueError):
            assess("test", [], {})

    def test_vision(self):
        def clean():
            return dict(first=1440, moved=[562, 562], blocked=[590, 590],
                        miss=[288, 288], by_command=[288]*5)
        key = vision.VISION["V451"]
        data = dict(aligned=clean(), shifted=clean(), vision=key, **{"pass": True})
        self.assertTrue(vision.paired(data, key)["passed"])
        # Aggregate passes 99%, but 10 missing cursors on blocked moves should veto it.
        data["shifted"].update(first=1430, blocked=[580, 590], by_command=[285,285,286,286,288])
        self.assertFalse(vision.paired(data, key)["passed"])
        with self.assertRaises(ValueError):
            vision.paired(data, vision.VISION["V450"])
        data["shifted"]["first"] = 1431
        with self.assertRaises(ValueError):
            vision.paired(data, key)
        del data["shifted"]
        with self.assertRaises(KeyError):
            vision.paired(data, key)


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.items = ["fresh-reentry", "small-backup", "request-history"]
        self.state = campaign.start(self.home, "test", "return", "metric", 20, 3, self.items)
        self.note = self.home / "report"
        self.note.write_text("test only")

    def test_no_overwrite_or_cross_study(self):
        with self.assertRaises(FileExistsError):
            campaign.start(self.home, "test", "return", "metric", 20, 3, self.items)
        with self.assertRaises(ValueError):
            campaign.admit(self.state, self.items[1], None, None)
        with self.assertRaises(ValueError):
            campaign.slug("../overlap")

    def test_admission(self):
        plan = "llm-fundamentals/tasks/00130-reentry.md"
        rules = {k: [dict(metric=k, group="all", op=">=", limit=1, min_count=2, reason="test")]
                 for k in ("input", "control", "measurement")}
        spec = self.home / "spec.json"
        spec.write_text(json.dumps(dict(id=self.items[0], plan=plan, setup="test", claim="demo",
                                        plan_sha256=campaign.digest(campaign.ROOT/plan), **rules)))
        data = self.home / "evidence.json"
        # Omit one required group, despite a self-reported pass.
        data.write_text(json.dumps({"spec_sha256": campaign.digest(spec), "passed": True,
                                    "observations": [dict(metric=k, group="all", value=1, count=2)
                                                     for k in ("input", "control")]}))
        with patch.object(campaign, "committed"):
            with campaign.locked(self.home, "test") as state:
                self.assertFalse(campaign.admit(state, self.items[0], spec, data)["passed"])
            with campaign.locked(self.home, "test") as state:
                self.assertEqual(campaign.next_item(state), (None, "blocked"))
                self.assertIsNone(state["active"])
            spec.write_text(spec.read_text()+" ")
            with self.assertRaises(ValueError):
                campaign.admit(self.state, self.items[0], spec, data)

    def test_stop_conditions(self):
        s = self.state
        s["deadline"] = time.time()-1
        self.assertEqual(campaign.next_item(s)[1], "time expired")
        s["deadline"] += 600
        with patch.object(campaign, "preflight", return_value={"passed": True}):
            for key in self.items[:2]:
                campaign.admit(s, key, None, None)
                self.assertIsNone(campaign.next_item(s)[0])
                campaign.finish(s, key, "inconclusive", "no evidence", self.note)
            self.assertEqual(campaign.next_item(s)[1], "two inconclusive studies")
            s["limit"] = 2
            self.assertEqual(campaign.next_item(s)[1], "study budget spent")
            s["history"][-1]["outcome"] = "success"
            self.assertEqual(campaign.next_item(s)[1], "success")

    def test_stops_on_stage_failure(self):
        out = self.home / "out"
        with patch.object(runner, "execute", side_effect=RuntimeError("gate failed")) as run:
            with self.assertRaises(RuntimeError):
                runner.trial(self.home, [("gate", ["test"]), ("costly", ["run"])], out, 1)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(json.loads((out / "run.json").read_text())["status"], "interrupted")

    def test_timeout(self):
        with self.assertRaises(runner.subprocess.TimeoutExpired):
            runner.execute([sys.executable, "-c", "import time; time.sleep(10)"],
                           self.home, self.home/"log", time.monotonic()+.1)


class CampaignCommands(unittest.TestCase):
    def test_full_cli_in_clean_checkout(self):
        """Use a temporary repo so even the committed-plan check runs as shipped."""
        import hashlib
        import shutil
        import subprocess

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("lab", "research_lab"):
                src, dest = runner.ROOT/name, root/name
                if src.is_file():
                    shutil.copy(src, dest)
                else:
                    shutil.copytree(src, dest)
            # Stand-in report paths satisfy the same queue validation as the real tree.
            for study in campaign.queue().values():
                for ref in study["evidence"]:
                    parent = root / campaign.TOPICS[ref[0]] / f"{int(ref[1:]):05d}-test"
                    parent.mkdir(parents=True, exist_ok=True)
                    (parent/"README.md").write_text("test")
            plan = root/"llm-fundamentals/tasks/00143-test.md"
            plan.parent.mkdir()
            plan.write_text("fixture only")
            spec = root/"spec.json"
            template = json.loads((root/"research_lab/example-spec.json").read_text())
            template.update(plan=str(plan.relative_to(root)), plan_sha256=campaign.digest(plan))
            spec.write_text(json.dumps(template))

            def command(*args, expected=0):
                result = subprocess.run(args, cwd=root, text=True, capture_output=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                return result.stdout

            command("git", "init", "-q")
            command("git", "add", str(spec), str(plan))
            command("git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "test")
            measures = [dict(metric=r["metric"], group=r["group"], value=v, count=r["min_count"])
                        for k, v in [("input", .2), ("control", .5), ("measurement", 0.)]
                        for r in template[k]]
            cli = ("./lab", "--home", str(root/"ledger"))
            for name, rows in (("ok", measures), ("bad", measures[:-1])):
                command(*cli, "start", name, "--minutes", "5", "--limit", "2",
                        "--items", "fresh-reentry", "small-backup",
                        "--objective", "test", "--success", "test")
                evidence = root/"observed.json"
                evidence.write_text(json.dumps(dict(spec_sha256=hashlib.sha256(spec.read_bytes()).hexdigest(),
                                                    observations=rows)))
                command(*cli, "admit", name, "fresh-reentry", "--spec", str(spec), "--evidence",
                        str(evidence), expected=0 if name=="ok" else 1)
                if name == "ok":
                    self.assertIn("Active fresh-reentry", command(*cli, "status", name))
                    command(*cli, "finish", name, "fresh-reentry", "success", "--finding",
                            "passed", "--report", str(plan))
                    self.assertIn("· success", command(*cli, "status", name))
                else:
                    self.assertIn("· blocked", command(*cli, "status", name))
                self.assertNotIn("Next ", command(*cli, "status", name))
                command(*cli, "admit", name, "small-backup", "--spec", str(spec),
                        "--evidence", str(evidence), expected=2)
