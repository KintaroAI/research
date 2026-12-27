/* F00065. Read the archive as data only. Execute the matching local engine. */
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const model = require("./try_model.js");

function extract(page, id) {
  const start = 'id="' + id + '">';
  const i = page.indexOf(start), j = page.indexOf("</script>", i);
  if (i < 0 || j < 0) throw new Error("Missing embedded " + id);
  return page.slice(i + start.length, j);
}

function audit(session, tests) {
  return tests.map(text => {
    model.checkPrompt(text);
    session.set(text);
    const end = session.frames[session.frames.length - 1];
    const frames = session.frames.map(f => {
      const {live, saved, tree, pair, mix, prior, posterior} = f;
      return {live, saved, tree, pair, mix, prior, posterior,
              counts: f.steps.map(s => s.hit ? s.hit.counts : null)};
    });
    // Editing and then restoring the middle cannot change the final distribution.
    const i = Math.floor(text.length / 2);
    const edited = text.slice(0, i) + (text[i] === "x" ? "y" : "x") + text.slice(i + 1);
    session.set(edited);
    assert.deepEqual(session.frames.slice(0, i).map(f => f.mix), frames.slice(0, i).map(f => f.mix));
    assert.deepEqual(session.set(text), end);
    session.set("");
    assert.deepEqual(session.set(text), end);
    return frames;
  });
}

function main() {
  const [file, prompt] = process.argv.slice(2);
  if (!file || !prompt) throw new Error('Usage: node try_model_cli.js comparison.html "once upon a "');
  const html = fs.readFileSync(file, "utf8");
  const local = fs.readFileSync(require.resolve("./try_model.js"), "utf8");
  if (extract(html, "inference") !== local) throw new Error("Engine differs. Use the matching source tag.");
  const session = model.open(JSON.parse(extract(html, "weights")));
  if (prompt === "--audit") {
    process.stdout.write(JSON.stringify(audit(session, JSON.parse(fs.readFileSync(0, "utf8")))));
    return;
  }
  model.checkPrompt(prompt);
  const f = session.set(prompt);
  const chars = Array.from(model.alphabet, (c, i) => ({
    character: c, probability: f.mix[i], tree: f.tree[i], live: f.live[i], saved: f.saved[i], pair: f.pair[i]
  })).sort((a, b) => b.probability - a.probability);
  const matched = f.steps.filter(s => s.hit).map(s => s.suffix);
  console.log(JSON.stringify({prompt, weights: {tree: .75, live: .25 * (1-f.prior), saved: .25 * f.prior},
                              matched, choices: chars}, null, 2));
}
try { main(); } catch (error) { console.error(error.message); process.exitCode = 1; }
