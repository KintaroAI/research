import unittest

from continuous import Journal
from handover_cases import generate
from handover_stream import answer, observe, literal
from handover_trial import audit_restart, replay, score
from handover_checks import check, attach_challenges


class TransferTest(unittest.TestCase):
    def test_pilot(self):
        rows = list(generate(True))
        for r in rows:
            for e in r["events"]:
                if "step" in e:
                    e.update(prediction=literal(e["text"]),writer="fixture")
            for q in r["questions"]:
                q["english"] = q["gold"]
        attach_challenges(rows)
        store = Journal()
        stores = replay(rows, store)
        check(rows, stores, audit_restart(rows, store), 0, 0)
        for result in score(rows).values():
            self.assertEqual(result["by_arm"]["record"]["complete"],8)
            self.assertEqual(result["by_arm"]["stale"]["by_question"]["city"],0)
            self.assertEqual(result["by_arm"]["position"]["complete"],0)
            self.assertEqual(result["gain"], [0,0,0])

    def test_bad_role(self):
        j = Journal()
        observe(j,"a","The red box has contained the coin throughout.")
        observe(j,"a","Alice gave the red box to Bob.",step=1,roles=["Mark","Bob"],writer="test")
        observe(j,"a","Alice is in Paris.")
        observe(j,"a","Mark is in Denver.")
        self.assertEqual(answer(j,"a","coin","city")["answer"],"Denver")
        self.assertEqual(answer(j,"a","coin","current")["status"],"missing-transfer")
        observe(j,"a","Sam handed the red box to Jane.",step=2)
        self.assertEqual(answer(j,"a","coin","middle")["status"],"conflict-handoff")
        self.assertEqual(answer(j,"a","coin","current")["answer"],"Jane")
        with self.assertRaises(ValueError):
            observe(j,"a","Alice received the red box to Bob.",step=2)
        self.assertEqual(answer(j,"b","coin","city")["status"],"missing-contains")


class CliTest(unittest.TestCase):
    def test_interruption(self):
        import tempfile
        from pathlib import Path
        from handover_cli import Desk, DEMO
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"stream"
            full = Desk(Journal())
            continuous = [full.step(line) for line in DEMO.splitlines()]
            relaunch = []
            with Journal(path) as store:
                first = Desk(store)
                for line in DEMO.splitlines()[:6]:
                    relaunch.append(first.step(line))
            with Journal(path) as store:
                second = Desk(store)
                for line in DEMO.splitlines()[6:]:
                    relaunch.append(second.step(line))
            self.assertEqual(continuous, relaunch)
            self.assertEqual([r["answer"] for r in continuous if "answer" in r],
                             ["Alice","Bob","Charlie","London",None,None,None,"Alice"])
            self.assertEqual(continuous[-2]["status"], "conflict-transfer")
