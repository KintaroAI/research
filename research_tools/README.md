# Search the research

Run `./research` from the repository root with Python 3.10 or newer. Each command reads the current
working tree into memory. It needs only the standard library. It never trains a model, executes a
Makefile, imports model code or reads checkpoints. No database setup or refresh step is required.

## Start with a question

| I need to… | Command |
|---|---|
| See the topics and coverage | `./research index` |
| Find techniques, reports, open questions and prior decisions | `./research find "catastrophic forgetting"` |
| See reviewed failures or caveats | `./research find "local competition" --negative` |
| Search inside every numbered report for a phrase | `./research find "the alarm stayed silent" --full-text` |
| Read the conditions for applying a technique | `./research tool temporary-branching` |
| Resolve a short reference to a report, code and reproduction files | `./research experiment F94` |
| Find connections across topics | `./research related C31` |
| Find code to reuse and its constraints | `./research code "self-generated retention"` |
| Check the catalog after editing | `./research check` |

Every command accepts `--json`. Use `./research index --json` to export all records to standard output.
Use `--limit 3` with `find` or `code` to restrict the output. The default is eight hits.

## Worked example for temporary branching

1. Start with `./research tool temporary-branching`. The alias identifies **Copying a learner under
   conflict**. [F85](../llm-fundamentals/00085-second-window/README.md) tried a permanent copy. The
   [temporary trial](../REUSABLE_PREDICTORS.md#1-temporary-branching) is still a proposal.
2. Use `./research find "catastrophic forgetting" --negative`. Read
   [F87](../llm-fundamentals/00087-smaller-shifts/README.md) for the missed change and
   [F94](../llm-fundamentals/00094-dream-check/README.md) for the false alarms. These findings motivate
   the [periodic control](../DECISIONS.md#test-temporary-branches-on-a-schedule-as-well-as-on-surprise).
3. Run `./research code "self-generated retention"` and `./research code temporary-branching`. Check
   [the two-predictor scorer](../llm-fundamentals/dev/dream_check.py) and
   [the three-predictor router](../llm-fundamentals/dev/third_branch.py) before reusing them.
   The first checks a fixed array shape. The latter expects losses in bits. Check the conversion once
   and compare identical predictions before measuring the effect of removing a parent. The existing
   training function `tick` still allows the parent to win updates. Verify it stays frozen during a trial.
4. Follow the [open question](../OPEN_QUESTIONS.md#can-a-generated-examination-identify-a-useful-parent-early)
   into the [design skill](../.agents/skills/experiment-design/SKILL.md). Keep real old examples for
   independent evaluation. The search results establish prior evidence and leave the new test open.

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

1. Cite a new report in the appropriate technique in [TOOLBOX.md](../TOOLBOX.md) and add its reference
   definition. Keep technique headings at level three under a problem category, between the worked
   examples and research priorities. Keep aliases for renamed concepts if useful.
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
