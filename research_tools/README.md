# Search the research

Run `./research` from the repository root with Python 3.10 or newer. Each command reads the current
working tree into memory. It needs only the standard library. It never trains a model, executes a
Makefile, imports model code or reads checkpoints. No database setup or refresh step is required.

## Start with a question

| I need to… | Command |
|---|---|
| Find and run the [associative memory suite](../MEMORY_EVAL.md) | `./research tool "associative memory"` then `./memory-eval check` |
| Load all method names with a practical finding per category | `./research brief` |
| Read just the lessons and how to combine them | `./research brief --short` |
| See the topics and coverage | `./research index` |
| Find techniques, reports, open questions and prior decisions | `./research find "catastrophic forgetting"` |
| Try a question in plain English | `./research find "Can a model test its memory without saving old examples?"` |
| Require an all-word match | `./research find "self-generated retention" --strict` |
| See reviewed failures or caveats | `./research find "local competition" --negative` |
| Search inside every numbered report for a phrase | `./research find "the alarm stayed silent" --full-text` |
| Read the conditions for applying a technique | `./research tool temporary-branching` |
| Resolve a short reference to a report, code and reproduction files | `./research experiment F94` |
| Find connections across topics | `./research related C31` |
| Find code to reuse and its constraints | `./research code "self-generated retention"` |
| Check the catalog after editing | `./research check` |

Every command accepts `--json`. Use `./research index --json` to export all records to standard output.
Use `--limit 3` with `find` or `code` to restrict the output. The default is eight hits.

## Starting with limited context

The [short guide](BRIEF.md) contains one finding or rule of thumb per category. The default
`./research brief` adds every method name from the current toolbox. Use a name verbatim with
`./research tool`. Follow only the leads relevant to the question. Check the original report
for the setting, comparator and limits. See the [fresh-session pilot](brief-pilot/README.md).

To combine tools, identify what one produces and when the next can use it. For instance,
`./research tool "Routing by cue order"` suggests an input to a command adapter. Check
`./research tool "Matched cues and centering"` before borrowing that adapter. A single inferred
mode bit needs a mapping into the expected cue pattern. Try the correct mode directly and then
shuffle the cue order at fixed brightness. This combination is a proposal.

## Worked example for temporary branching

1. Start with `./research tool temporary-branching`. The alias identifies **Copying a learner under
   conflict**. [F85](../llm-fundamentals/00085-second-window/README.md) tried a permanent copy. The
   [temporary trial](../llm-fundamentals/00096-early-branch/README.md) protected skills with early
   scheduled forks, but the rule at 128 kept excess capacity on ordinary stories.
   [F98](../llm-fundamentals/00098-rolling-backup/README.md) found that the first 32-update
   decision missed two i/o backups with Incoming. Its next trial recovered both.
2. Use `./research find "catastrophic forgetting" --negative`. Read
   [F87](../llm-fundamentals/00087-smaller-shifts/README.md) for the missed change and
   [F94](../llm-fundamentals/00094-dream-check/README.md) for the false alarms. These findings motivate
   the [periodic control](../DECISIONS.md#test-temporary-branches-on-a-schedule-as-well-as-on-surprise).
3. Run `./research code "self-generated retention"` and `./research code temporary-branching`. Check
   [the two-predictor scorer](../llm-fundamentals/dev/dream_check.py) and
   [the three-predictor router](../llm-fundamentals/dev/third_branch.py) before reusing them.
   The first checks a fixed array shape. The latter expects losses in bits. Check the conversion once
   and compare identical predictions before measuring the effect of removing a parent. F96 uses
   [train_copy](../llm-fundamentals/dev/early_branch.py) to exclude the frozen original from updates.
   The earlier three-way `tick` can still update it.
4. Follow the [open question](../OPEN_QUESTIONS.md#can-a-generated-examination-identify-a-useful-parent-early)
   into the [design skill](../.agents/skills/experiment-design/SKILL.md). Keep real old examples for
   independent evaluation. Check on new passages before changing the decision clock.

## Reading the results

- **Methods** come from the [toolbox](../TOOLBOX.md#find-a-tool). Use a title, heading slug or alias.
  Multiple methods can share a search term. Use `find` to choose a specific slug when `tool` reports ambiguity.
- **Reports** use the toolbox labels. Padded forms such as `vm-00481`, `ts-00033`, `c/00031` and
  `F00094` work too. The two F5 reports need `F5-GPU` or `F5-CUDA`. Report summaries are brief excerpts.
  Consult the original report and tagged revision for claims and reproduction.
- **Notes** index the sections of the plan, open questions and decisions. A proposed method can appear
  beside a completed report. The file and line identify which is which.
- **Search** ranks exact names and aliases first, then phrases and matches containing all search words.
  Default search uses method descriptions, metadata, report titles and openings, and the research notes.
  For questions with at least four distinct words after removing common question words, the terms
  missing from the title and aliases must occur together within 128 words, or the query length if
  longer. This keeps unrelated experiments in a large method entry from forming an accidental answer.
  Short keyword queries still check the full entry.
  If that fails, ordinary `find` can suggest partial matches in the complete reports and catalog. This
  uses an in-memory SQLite index when Python's SQLite includes FTS5. It weights titles more heavily,
  preserves the best two matches and makes room for a related method in the top three. A word absent
  from the entire index can suppress suggestions. Try a shorter question if needed.
  Partial matches list the overlapping words and include `partial: true` in JSON. Treat these as leads
  and verify the actual claim in the report. Use `--strict` to suppress suggestions. Code lookups,
  negative findings and literal searches always skip the fallback.
  Full-text search returns the first literal hit per report, ignoring case and wrapped whitespace.
  The negative filter lists hand-checked caveats for matching methods. A missing result means the catalog
  has no matching entry. Try a full-text query before concluding that a test has never failed.
- **Code** distinguishes curated symbols in the current checkout from files linked in a report. For
  older reports it also lists filenames mentioned in the text or Makefile when they resolve to a single
  file in the experiment or topic source directories. These are leads to verify against the original
  revision. The Makefile is listed when available. Line numbers are resolved on demand.
- **Related** shows explicit method relationships in either direction and groups other reports that use
  the same method. Sharing a method alone says nothing about whether the experiments agree.

## Maintaining the index

Use the [completion checklist](../AGENTS.md#complete-a-research-iteration) for every finished iteration.
A pre-existing reference can pass validation while its description still says the run is underway.
Compare the lookup results and guidance with the final report before tagging.

1. Cite a new report in the appropriate technique in [TOOLBOX.md](../TOOLBOX.md) and add its reference
   definition. Keep technique headings at level three under a problem category, between the worked
   examples and research priorities. Keep aliases for renamed concepts if useful.
   Methods enter the brief automatically. For a new category add one short line to [BRIEF.md](BRIEF.md)
   following the existing format, with report IDs cited by that category. Update a lesson when evidence
   changes its interpretation. Keep the entry and category counts above the index and the report totals in
   Coverage current. The catalog checks those counts and IDs. Review the wording by hand.
2. For frequently reused techniques, add a record to [methods.json](methods.json) under the exact heading
   slug. Follow the existing examples. Include aliases, inputs, outputs, evidence, limits, a next test,
   and code as repository paths or `path.py:top_level_symbol`. Key negative findings by a cited report ID
   and related methods by their slug. Give each link a reason. Use an empty object for no known caveats.
   Keep detailed measurements in the report. Other methods remain searchable through their toolbox text.
3. Follow the [synthesis workflow](../.agents/skills/research-synthesis/SKILL.md) when research changes a
   decision or the next step. Update each fact where it belongs.
4. Run `./research check` for coverage and stale references, then
   `python3 -m unittest discover -s research_tools` for behavior. Check the affected lookup and review
   the evidence manually. A valid symbol name cannot establish compatibility.

## Testing research usefulness

The [independent critic test](critique/README.md) kept the full plans and applied 16 proposed
checks to saved observations. The solo editor won six of eight comparisons. One check uncovered
a new distinction between recognition and forecasting. When requesting a check, ask which conclusion
it could change and how many observations can actually contribute to it.

The [blind evaluation of experiment design](reasoning/README.md) compared 72 forecasts with recorded
outcomes and reviewed proposals against 12 historical plans. Giving reviewers the full plans changed
which designs they preferred. [Rebuild the scores](reasoning/REPRODUCE.md) from the saved responses.
The evaluation held the evidence constant so it could test design advice separately from search.

Run `python3 -m research_tools.evaluate` from the root. It compares strict and default search on
[fixed cases](search_cases.json). A hit means the target report or a technique citing it appeared in
the first three results. The score counts direct reports separately. Questions with no expected report
test whether the search returns unrelated leads. No model training or historical data files are needed.

On 27 December 2026, both modes found all eight keyword targets. Default search found 21 of 24
development questions and 9 of 12 independently written questions. Seven of those nine led directly
to the report. Strict search missed all 12. Default search also offered unrelated leads on two of
five independent controls. These small sets measure retrieval. They cannot establish the correctness of
an agent's answer. Treat all published cases as regression tests for future changes. Reserve fresh
questions and off-topic controls before tuning again.

For an end-to-end check, give two fresh sessions the same unfamiliar question and the same reading
budget. One uses ordinary repository search and one uses the discovery workflow. Require a primary
report, the actual measurement and denominator, a competing explanation, the function computing
the metric and a limit on the claim. Score answers against the report and code before comparing time.
Use separate questions to check handoff, experiment design and review. Keep training disabled during
these checks.
