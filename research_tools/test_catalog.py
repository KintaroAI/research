"""Read-only integration tests using the working research catalog."""

import json
import sqlite3
import subprocess
import unittest
from unittest.mock import patch

from research_tools.catalog import Catalog, ROOT, SERIES, all_words_match, no_duplicates, validate_records
from research_tools.evaluate import grade


class CatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Catalog()

    def test_inventory_and_guides(self):
        expected = {str(p.relative_to(ROOT)) for topic in SERIES.values()
                    for p in (ROOT / topic).glob("[0-9]*/README.md")}
        self.assertEqual(expected, {r["location"] for r in self.c.reports.values()})
        self.assertEqual(len(expected), len(self.c.reports))
        self.assertEqual(self.c.check(), [])

    def test_inventory_catches_stale_display_counts(self):
        text = (ROOT / "TOOLBOX.md").read_text()
        for old in (" entries in ", " numbered reports**", "| Columns | "):
            with self.subTest(old=old):
                bad = text.replace(old, " (stale) ")
                self.assertEqual(len(list(self.c._inventory_errors(bad))), 1)

    def test_methods_and_locations(self):
        lines = (ROOT / "TOOLBOX.md").read_text().splitlines()
        for key, method in self.c.tools.items():
            self.assertEqual(self.c.tool_key(key), key)
            line = int(method["location"].split(":")[1])
            self.assertEqual(lines[line-1], "### " + method["title"])

    def test_brief_lists_every_method_once(self):
        rows = self.c.brief()["categories"]
        titles = [t for row in rows.values() for t in row["methods"]]
        self.assertCountEqual(titles, [t["title"] for t in self.c.tools.values()])
        for category, row in rows.items():
            self.assertTrue(row["reports"])
            for title in row["methods"]:
                self.assertEqual(self.c.tools[self.c.tool_key(title)]["category"], category)

    def test_brief_rejects_stale_evidence_and_missing_categories(self):
        source = (ROOT / "research_tools/BRIEF.md").read_text()
        for bad in (source.replace("(S33).", "(F40)."),
                    source.replace("- **Sorting signals**", "- **Unknown**"),
                    "\n".join(s for s in source.splitlines() if "**Sorting signals**" not in s)):
            with patch("pathlib.Path.read_text", return_value=bad):
                with self.assertRaises(ValueError):
                    self.c.brief()

    def test_brief_pilot_totals(self):
        pilot = json.loads((ROOT / "research_tools/brief-pilot/pilot.json").read_text())
        totals = {name: [0, 0] for name in pilot["guides"]}
        for name in totals:
            self.assertEqual(len(pilot["lookups"][name]), 16)
        for case in pilot["cases"]:
            for i, review in enumerate(case["reviews"]):
                self.assertCountEqual(review["labels"].values(), totals)
                for letter, name in review["labels"].items():
                    self.assertEqual(len(review[letter]), 6)
                    self.assertLessEqual(len(case["answers"][name].split()), 110)
                    totals[name][i] += sum(review[letter])
        self.assertEqual(totals, {"index": [23, 21], "short": [21, 21], "full": [24, 24]})

    def test_report_ids(self):
        for value, key in [("vm-00481", "V481"), ("ts-00033", "S33"), ("C/00031", "C31"),
                           ("f00094", "F94"), ("F5-GPU", "F5-GPU"), ("F5-CUDA", "F5-CUDA")]:
            self.assertEqual(self.c.require_report(value), key)
        for value in ("F5", "V48", "S24", "../README.md"):
            with self.assertRaises(ValueError):
                self.c.require_report(value)
        with self.assertRaisesRegex(ValueError, "F5-GPU"):
            self.c.find("F5")

    def test_aliases_and_inputs(self):
        hits = self.c.find("catastrophic forgetting")
        self.assertIn("self-generated-retention-tests", {h["key"] for h in hits})
        self.assertIn("copying-a-learner-under-conflict", {h["key"] for h in hits})
        with self.assertRaises(ValueError):
            self.c.tool_key("catastrophic forgetting")
        self.assertEqual(self.c.tool_key("temporary-branching"), "copying-a-learner-under-conflict")
        self.assertEqual(self.c.find("no historical examples")[0]["key"], "self-generated-retention-tests")
        self.assertTrue(self.c.find("protect a parent without stored examples"))
        self.assertEqual(self.c.find("low-rank corrections")[0]["key"], "pricing-a-private-path")

    def test_negative_evidence_and_cross_topic_links(self):
        hits = self.c.find("local competition", negative=True)
        self.assertTrue({"S33", "C31"} <= {h["key"] for h in hits})
        self.assertTrue(all(h["kind"] == "caveat" for h in hits))
        self.assertEqual([h["key"] for h in self.c.find("F94", negative=True)], ["F94"])
        links = self.c.related("C31")
        self.assertIn("S33", links["related"]["rejecting-links-explained-by-shared-activity"]["reports"])
        self.assertIn("C30", links["cites"])
        self.assertNotIn("C31", links["same_method"])

    def test_generated_exam_reuse(self):
        hits = list(self.c.code("self-generated retention"))
        sampler = next(h for h in hits if "(sample)" in h["location"])
        self.assertEqual(sampler["kind"], "curated")
        self.assertIn("dream_check.py:", sampler["location"])
        self.assertTrue(sampler["limits"])
        report = self.c.reports["F94"]
        self.assertIn("llm-fundamentals/dev/dream_check.py", report["code"])
        self.assertTrue(report["makefile"].endswith("/Makefile"))
        self.assertTrue(report["plans"])

    def test_legacy_source_names_are_labeled_as_leads(self):
        for key, file in [("F16", "prepare_heldout.py"), ("F21", "facts/train.py")]:
            hits = list(self.c.code(key))
            lead = next(h for h in hits if h["location"].endswith(file))
            self.assertEqual(lead["kind"], "filename mention")

    def test_find_prior_decision_and_question(self):
        paths = {h["location"].split(":")[0] for h in self.c.find("temporary branching")}
        self.assertTrue({"OPEN_QUESTIONS.md", "DECISIONS.md", "REUSABLE_PREDICTORS.md"} <= paths)

    def test_phrase_in_report_body(self):
        result = list(self.c.report_passages("The alarm stayed silent for all 512 updates"))
        match = next(hit for hit in result if hit["key"] == "F87")
        self.assertIn("README.md:", match["location"])

    def test_unrelated_passages_do_not_form_one_question(self):
        topic = ["memory"]
        query = "memory archive model retrieval keys"
        self.assertTrue(all_words_match(query, topic, "archive " + "word " * 124 + "model retrieval keys"))
        self.assertFalse(all_words_match(query, topic, "archive " + "word " * 125 + "model retrieval keys"))
        self.assertTrue(all_words_match(query, topic, "archive " + "word " * 200 + "keys retrieval model archive"))
        self.assertTrue(all_words_match("archive model", topic, "archive " + "word " * 200 + "model"))
        self.assertFalse(all_words_match("archive model", topic, "archive"))

    def test_partial_search_only_after_a_miss(self):
        db = sqlite3.connect(":memory:")
        try:
            if not db.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]:
                self.skipTest("SQLite lacks FTS5")
        finally:
            db.close()
        query = "Can a model test its memory without saving old examples?"
        self.assertEqual(self.c.find(query, strict=True), [])
        hits = self.c.find(query)
        self.assertTrue(all(h.get("partial") and h["matched_terms"] for h in hits))
        self.assertIn(grade(self.c, "F94", hits[:3]), ("method", "report"))
        self.assertEqual(self.c.find(query, negative=True), [])
        self.assertEqual(list(self.c.code(query)), [])
        self.assertFalse(self.c.find("How do local cells rank qqqunknownxyz?"))
        self.assertEqual(self.c.find("self-generated retention"),
                         self.c.find("self-generated retention", strict=True))

    def test_workflow_handoff_and_scoring(self):
        self.assertIn("REUSABLE_PREDICTORS.md#where-to-resume", self.c.notes)
        locations = " ".join(h["location"] for h in self.c.code("matched cues and centering"))
        for function in ("movement", "measure", "play"):
            self.assertIn(f"({function})", locations)

    def test_stale_metadata(self):
        bad = dict(code=["llm-fundamentals/dev/dream_check.py:wrong_symbol"],
                   negative={"V1": "wrong report"}, related={"missing-slug": "unknown"})
        with patch.dict(self.c.metadata["self-generated-retention-tests"], bad):
            errors = "\n".join(self.c.check())
            for problem in ("wrong_symbol", "V1", "missing-slug"):
                self.assertIn(problem, errors)

    def test_malformed_records(self):
        with self.assertRaises(ValueError):
            no_duplicates([("title", 1), ("title", 2)])
        record = self.c.metadata["self-generated-retention-tests"]
        for field, value in [("aliases", "a"), ("negative", []), ("related", ["bad"]), ("related", {"a": " "})]:
            with self.assertRaisesRegex(ValueError, field):
                validate_records({"case": {**record, field: value}})


class CommandTest(unittest.TestCase):
    def run_search(self, *args):
        return subprocess.run([str(ROOT / "research"), *args], cwd=ROOT.parent,
                              text=True, capture_output=True, timeout=30)

    def test_machine_readable_and_limits(self):
        run = self.run_search("find", "catastrophic forgetting", "--json", "--limit", "2")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(len(json.loads(run.stdout)), 2)
        self.assertEqual(run.stderr, "")

    def test_compact_text_and_json(self):
        short = self.run_search("brief", "--short")
        self.assertEqual(short.returncode, 0, short.stderr)
        self.assertEqual(short.stdout, (ROOT / "research_tools/BRIEF.md").read_text())
        brief = self.run_search("brief")
        self.assertEqual(brief.returncode, 0, brief.stderr)
        self.assertIn("Self-generated retention tests", brief.stdout)
        self.assertLess(len(brief.stdout), 10_000)
        self.assertLess(len(short.stdout), 4_000)
        data = json.loads(self.run_search("brief", "--json").stdout)
        self.assertIn("S33", data["categories"]["Sorting signals"]["reports"])

    def test_invalid_and_empty_queries(self):
        run = self.run_search("experiment", "F5")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("F5-CUDA", run.stderr)
        run = self.run_search("find", "no-such-entry-666", "--json")
        self.assertEqual(json.loads(run.stdout), [])


if __name__ == "__main__":
    unittest.main()
