# When to look back

Build a standalone reader for the [memory retrieval study](../../../RETRIEVAL_STUDY.md).
The published version lives at
[~/data/research/2026-12-31-retrieval/index.html](/home/user/data/research/2026-12-31-retrieval/index.html).
Open it directly or unpack [retrieval.zip](/home/user/data/research/2026-12-31-retrieval/retrieval.zip).
Navigation, search, the story replay and both tabs of each report work offline.
External code links use the corresponding Git revision. Clicking an archive
reference shows the local path.

From the repository root with the topic environment, the recorded experiment
folders and Git tags present, run

```sh
llm-fundamentals/dev/venv/bin/python -B llm-fundamentals/dev/retrieval_browser/build.py
node llm-fundamentals/dev/retrieval_browser/check.cjs
(cd ~/data/research/2026-12-31-retrieval && sha256sum -c SHA256SUMS)
```

The builder takes `--data` pointing at the directory containing
`exp_00257` and the other experiments and `--output` for the delivery
folder. It checks each tagged plan, spec and report, the matching setup
and results, and the prediction arrays used to reconstruct individual
examples. The CSV links each result to its outcome, revision and SHA-256.
Use the experiment Makefiles for full numerical replay. The optional
browser test needs Node, Playwright and Chromium. Its first argument
overrides the delivery folder and the second saves inspection screenshots.

Each replay example is the median by four-bit gain inside a stated
outcome group. Groups can overlap. The story text is the observed text,
and green marks overlap with the displaced source. Search, timing and
budget panels are separate experiments. No inference service runs while
browsing. All generated files stay in the data folder.
