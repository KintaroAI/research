"""Contract tests for future retrieval and reader implementations."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import compare, example, mqar, musique, probes, public, schema, systems
from .metrics import score, stats
from .run import evaluate, no_overlap, query
from .schema import Case, Query

ROOT = Path(__file__).resolve().parents[3]


def run_case(case, system="notebook", reader=None, k=4):
    return evaluate(case, "test", 16, system, systems.system(system, 610), reader, k)[1]


class Tests(TestCase):
    def test_controlled_probes(self):
        for family in probes.FAMILIES:
            cases = list(probes.build(family, 16, 610))
            self.assertTrue(cases)
            self.assertEqual(cases, list(probes.build(family, 16, 610)))
            for case in cases:
                oracle = run_case(case, "oracle")
                blank = run_case(case, "empty")
                for q, good, bad in zip(case.queries, oracle, blank, strict=True):
                    public.controls(q)
                    if q.support:
                        self.assertEqual(good["scores"]["all"], 1)
                        self.assertEqual(bad["scores"]["all"], 0)
                    else:
                        self.assertEqual(good["scores"], {"empty": 1})

    def test_indirect_and_counterfactual(self):
        codes = set()
        for seed in range(80):
            case, = probes.build("bridges", 16, seed)
            indirect, literal = case.queries
            self.assertEqual(no_overlap(indirect, case.records), list(indirect.support))
            self.assertEqual(no_overlap(literal, case.records), [])
            chain, = probes.build("chains", 16, seed)
            self.assertEqual(sum("local code" in r for r in chain.records), 2)
            codes.add(chain.queries[-1].answers)
            a, b = probes.build("constraints", 16, seed)
            self.assertEqual(a.queries[0].text, b.queries[0].text)
            self.assertNotEqual(a.queries[0].answers, b.queries[0].answers)
            changed = [i for i, (x, y) in enumerate(zip(a.records, b.records), 1) if x != y]
            self.assertEqual(changed, list(a.queries[0].support))
        self.assertGreater(len(codes), 1)

    def test_mqar_alignment_and_damage(self):
        x = [1, 8, 2, 9, 2, 7, 1, 3]
        y = [-100]*4 + [9, -100, 8, -100]
        case = mqar.convert("one", x, y, 2)
        self.assertEqual([q.at for q in case.queries], [2, 3])
        self.assertEqual([q.support for q in case.queries], [(2,), (1,)])
        self.assertEqual([q.answers for q in case.queries], [("tokjx",), ("tokix",)])
        for a, b in ((x, y[::-1]), (x, y[:-1]), (x, y[:4]+[8]+y[5:]),
                     ([0]+x[1:], y), (x[:2]+[1]+x[3:], y), (x[:3]+[8]+x[4:], y)):
            with self.assertRaises(ValueError):
                mqar.convert("broken", a, b, 2)
        generated = mqar.generate(16, 610)
        for system in ("notebook", "newest", "spaced"):
            rows = run_case(generated, system, example.answer)
            self.assertEqual([r["scores"]["em_all"] for r in rows], [1]*8)
        blank = run_case(generated, "empty", example.answer)
        self.assertEqual([r["scores"]["refused"] for r in blank], [1]*8)

    def test_musique(self):
        row = dict(id="case", question="Who owns it?", answerable=True,
                   question_decomposition=[{"paragraph_support_idx": n} for n in (6,4)],
                   answer="Tina", answer_aliases=["T."],
                   paragraphs=[dict(idx=n, title="Article", paragraph_text="Source",
                                    is_supporting=n != 5) for n in (5,4,6)])
        case = musique.convert(row)
        self.assertEqual(case.queries[0].support, (2,3))
        self.assertEqual(case.records, ("Article\nSource",)*3)
        row["question_decomposition"][0]["paragraph_support_idx"] = 5
        with self.assertRaises(ValueError):
            musique.convert(row)
        with self.assertRaises(ValueError):
            musique.convert(dict(row, answerable=False))

    def test_stream_boundary_and_intervention(self):
        q = Query("Where?", 1, (1,), ("here",), "update")
        stream = Case("hidden", ("here", "there"), (q, replace(q, at=2, support=(2,), answers=("there",))))
        events = []

        class Spy:
            def observe(self, text):
                events.append(text)

            def ask(self, text, k):
                events.append((text,k))
                return {"ranking": [1]}

        def reader(question, hits):
            events.append(list(hits))
            return {"answer": "here"}

        _, rows = evaluate(stream, "test", 16, "spy", lambda work: Spy(), reader, 1)
        self.assertEqual(events, ["here", ("Where?",1), [(1,"here")],
                                  "there", ("Where?",1), [(1,"here")]])
        self.assertEqual([r["scores"]["em_all"] for r in rows], [1, 0])
        case, = probes.build("revisions", 16, 610)
        rows = run_case(case)
        self.assertEqual([r["scores"]["all"] for r in rows if r["support"]], [1]*4)
        self.assertEqual(rows[2]["ranking"][0], case.queries[2].support[0])
        changed = replace(case, records=case.records[:-1]+("future clue",))
        self.assertEqual([r["ranking"] for r in rows[:2]],
                         [r["ranking"] for r in run_case(changed)[:2]])

    def test_refuse_malformed_participants(self):
        q = Query("where", 2, (2,), ("here",), "g")
        for reply in (None, {}, {"ranking":[3]}, {"ranking":[0]}, {"ranking":[True]},
                      {"ranking":[1,1]}, {"ranking":[1,2]}, {"ranking":[1],"answer":""},
                      {"ranking":[],"reads":-1}, {"ranking":[],"extra":"hidden"}):
            with self.assertRaises(ValueError):
                query(type("Bad", (), {"ask":lambda *args: reply})(), q, ("a","b"), 1, False, None)
        with self.assertRaises(ValueError):
            Query("where", 1, (2,), ("here",), "g")
        with self.assertRaises(ValueError):
            Case("bad", ("here","there"), (q, replace(q, at=1, support=(1,))))

    def test_partial_answers_and_denominators(self):
        q = Query("why", 3, (1,3), ("Ada Lovelace","Ada"), "two-hop")
        partial = score(q, [2,3], {"answer":" ADA "})
        self.assertEqual((partial["all"], partial["any"], partial["recall"], partial["rr"]),
                         (0,1,.5,.5))
        self.assertEqual((partial["em"], partial["em_all"]), (1,0))
        self.assertNotIn("em_when_all", partial)
        self.assertEqual(score(q, [1,3], {"answer":"Ada   LOVELACE"})["em_when_all"], 1)
        self.assertNotIn("em", score(q, [], {}))
        self.assertEqual(score(q, [], {"answer":None})["refused"], 1)
        case, = probes.build("revisions", 16, 610)
        s = stats(run_case(case, "empty", example.answer))["scores"]
        self.assertEqual(s["abstained"], dict(n=2, total=2, mean=1))
        self.assertEqual(s["em"]["n"], 4)
        self.assertNotIn("em_when_all", s)
        case, = probes.build("chains", 16, 610)
        small = stats(run_case(case, "oracle", k=2))
        self.assertEqual(small["too_many_sources"], 2)
        self.assertEqual(small["scores"]["all"]["n"], 3)

    def test_chunk_address(self):
        q = Query("found", 2, (2,), ("yes",), "g")
        case = Case("long", ("no evidence", "found "+" "*8186+"found"), (q,))
        row, = run_case(case)
        self.assertEqual(row["ranking"], [2])
        self.assertEqual((row["candidates"],row["zero_overlap"]), (2,[]))

    def test_paired_and_mismatched_reports(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            cmd = [sys.executable, str(ROOT/"memory-eval"), "run", "chains", "--sizes", "16",
                   "--system", "oracle", "--system", "empty"]
            for depth, folder in [(3, a), (4, b)]:
                subprocess.run(cmd+["-k", str(depth), "--out", str(folder)], capture_output=True, check=True)
            result, = compare.paired(a, "empty", "oracle")["results"]
            self.assertEqual((result["n"], result["candidate"], len(result["gained"])), (3,2,2))
            with self.assertRaisesRegex(ValueError, "unmatched k"):
                compare.paired(a, "empty", "oracle", other=b)
            with self.assertRaisesRegex(ValueError, "no eligible"):
                compare.paired(a, "empty", "oracle", metric="em")
            log = a/"queries.jsonl"
            log.write_text(log.read_text().splitlines()[0]+"\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                compare.paired(a, "empty", "oracle")

    def test_cli_files_and_plugins(self):
        with TemporaryDirectory() as tmp:
            data, out = Path(tmp)/"input.jsonl", Path(tmp)/"output"
            case = mqar.generate(16, 610)
            data.write_text(json.dumps(asdict(case))+"\n")
            self.assertEqual(list(schema.load(data)), [case])
            command = [sys.executable, str(ROOT/"memory-eval"), "run", "jsonl", "--data", str(data),
                       "--system", example.__file__, "--reader", example.__file__, "--json", "--out", str(out)]
            child = subprocess.run(command, check=True, cwd=tmp, capture_output=True)
            report = json.loads((out/"report.json").read_text())
            self.assertEqual(report, json.loads(child.stdout))
            self.assertEqual(report["results"][0]["scores"]["em_all"]["total"], 8)
            self.assertEqual(len((out/"queries.jsonl").read_text().splitlines()), 8)
            self.assertNotIn(case.records[0], (out/"queries.jsonl").read_text())
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
