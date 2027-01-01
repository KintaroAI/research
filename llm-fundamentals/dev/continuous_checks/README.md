# Can a new observation arrive before the previous answer?

[Step through 16 recorded changes](/home/user/data/research/llm-fundamentals/exp_00610/001_pickup/tag/updates.html) · [Notebook guide](../../../CONTINUOUS_MEMORY.md) · [F610 study](../../00610-memory-pickup/README.md) · [Release logs](/home/user/data/research/llm-fundamentals/exp_00610/001_pickup/tag/)

The answer should stay consistent with the records visible when the
request began reading. If a fact changes before the response is sent,
asking again should give the new fact. These checks exercise the
released notebook at `exp/00610`. They use existing records, requests,
model weights and scores. They do not measure a new retrieval method.

## A reply in progress

In the recorded example for Ben the reader chose the story about
playing with blocks. The latest visit was Berlin, observation 9.
The CPU recorded Chicago at observation 16,411 while the first
reply was still outstanding. The update acknowledgment arrived at
103 ms and the first reply at 301 ms. The first reply used Berlin
as of 16,410. Asking again yielded Chicago as of 16,411.

| Check | What to look for |
|---|---|
| [Concurrent changes](arrival.py) | On a temporary copy, reconstruct the initial prefix of the incremental notebook. Find one previously accepted request per name. Remove its explicit cutoff. Send a visit update about 90 ms after dispatch and check whether a reply is already readable. Compare the entire first result with the earlier version, then repeat the request with the new visit. |
| [Historical reads](arrival.py) | Replay the fixed earlier requests while still adding text, catch up on summaries at the end and compare both note views, postings, facts and originals with the serial archive. |
| [Context for a reasoning model](packet.py) | Add a question to every recorded live command. Check all rankings, the exact records, cutoff, fragment and question in every prepared message. Require clarification instead when evidence is ambiguous. Do not request an answer draft. |
| [Chronology](timeline.py) | Page through a working copy of the full exported notebook and compare each observation with the original inputs in order. |
| [Restart and import](ingest.py) | Import from an empty file using guarded appends. Deliberately retry the last acknowledged event after each reopen. Build the pair directory at the end. Compare all six source and index tables with the export. This CPU check writes no model notes. |

In the first release check all 12 eligible pilot names and all 16
main names received the expected fact before and after the update.
The app reproduced all 384 main historical responses. For 256 of
these requests we also submitted a new passage and received its
write acknowledgment while the old request was outstanding. Both
views of all 16,640 notes matched when the final 256 had been added.
The [viewer](updates.py) cross-checks the recorded visit numbers
and command evidence before displaying these timings.

These are client timings on a single RTX 3090 and local storage.
They do not identify where the GPU was during a write. A machine
that finishes responding before the update can commit fails to
exercise the overlap. A previously accepted name can still refer
to the wrong story. No new claim about accuracy follows from a
reproduced answer.

The CPU replay recovered all 65,568 observations across 2,049 pages.
A separate import into a fresh local file used eight processes in
sequence and refused all seven stale retries. It matched the 65,536
passages, 32 fact versions, 2,007,556 word postings and 16,081,346
pairs. Model notes were absent throughout that import.

### What enters a reasoning prompt?

All 96 pilot and 1,536 main commands retained the same candidates,
scores and cutoff when we attached a question. Of the main requests,
768 prepared one passage, 715 prepared one passage and the relevant
fact version, and 53 asked for clarification about missing or ambiguous
names. The largest message was 3,062 UTF-8 bytes. We parsed each
ready message and checked its JSON payload against the visible
records, fragment and question. Clarifications had a nonempty
request and no message. The database digest was unchanged. None of these checks asked the
model to draft an answer. A correctly assembled message can still
refer to a different story.

The repeat through this directory’s Makefile matched all visit
choices and message digests for both splits. The repeated CPU
import also matched the original rows. It used temporary RAM-backed
storage, so its times are unsuitable for estimating disk performance.

## Run locally

Use this directory with the [study environment and saved outputs](../../00610-memory-pickup/README.md#reproduce-the-study).
The first release check used the extracted command, an archive of
`exp/00610` and the original measurements including
`writer/incremental.db`, `restore/saved/live.jsonl` and `live/live.jsonl`.
Use a trusted local build. `setup` checks the checksum manifest and
compares the launcher and packaged Python sources with the checkout.
It creates a new working directory. Use a few GB of local disk for
the copy and the temporary comparisons. Keep the same shell variables
throughout. The replay scripts leave the original notebooks untouched.

```bash
export WORK="$(mktemp -d)/checks"
make setup timeline
make ingest
make arrivals
make page
make messages
```

The setup, timeline and import targets use CPU only. Run the GPU targets
`arrivals` and `messages` serially. Each starts with the pilot.
The appender has no neural model. The reader loads one model at a time.
The `page` target uses the results of `arrivals` and requires Playwright
for Node with Chromium. Open `$WORK/updates.html` offline. To rebuild
just the page from the saved records, use the existing check directory.

```bash
export MEMORY_RESULTS="$HOME/data/research/llm-fundamentals/exp_00610/001_pickup"
make page WORK="$MEMORY_RESULTS/tag"
```

Override `PAGES` for the verified ZIP directory, `MEMORY_RESULTS` for
the original pilot and main measurements, and `PYTHON` and `MODEL`
for the study environment. Absolute paths work across subprocesses.
The scripts use assertions. Keep Python optimization off.
