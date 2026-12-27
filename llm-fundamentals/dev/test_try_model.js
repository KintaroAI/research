"use strict";
const assert = require("node:assert/strict");
const tm = require("./try_model.js");

function close(a, b, tol=1e-13) { assert.ok(Math.abs(a - b) < tol, a + " differs from " + b); }

for (const invalid of ["", "aB", "12", "abc\n", "a\tb", "foo,", "a".repeat(129)]) {
  assert.throws(() => tm.checkPrompt(invalid));
}
for (const text of [" ", "a", "a  b ", "z".repeat(128)]) tm.checkPrompt(text);
assert.equal(tm.sample([.1,.3,.6], .1), 1);
assert.equal(tm.sample([.1,.3,.6], 0), 0);
assert.equal(tm.sample([.1,.3,.6], .9999), 2);
assert.throws(() => tm.sample([.5,.5], 1));
for (const [x, value] of [[0,0], [1,.8413447460685429], [3,2.9959503059051098],
                           [-1,-.15865525393145707], [-4,-.00012668496733247967], [30,30], [-30,0]]) {
  close(tm.gelu(x), value);
}
assert.deepEqual(tm.softmax([-5000,-5000]), [.5,.5]);
assert.deepEqual(tm.belief(null, 23), {prior: .5, posterior: null});
const seen = tm.belief({prior:.5, live:[.2], saved:[.8]}, 0);
close(seen.posterior, .8);
close(seen.prior, (1 + .8 * 254)/256);

// Minimal SFX1 tree, including an absent parent and a 39-bit key.
function tinyTree() {
  const n = [1,1,0,1,0,0,0,0,1], len = 4, raw = Buffer.alloc(40 + 8*len + 4*(len+9) + 4*len);
  raw.write("SFX1");
  let key = 40, offset = 40 + 8*len, word = offset + 4*(len+9);
  for (let k=0;k<9;k++) {
    raw.writeUInt32LE(n[k], 4+4*k);
    offset += 4;
    if (!n[k]) continue;
    raw.writeBigUInt64LE(BigInt(27**k-1), key);
    key += 8;
    raw.writeUInt32LE(1, offset);
    offset += 4;
    raw.writeUInt32LE((3 << 5) + k, word);
    word += 4;
  }
  return raw;
}
const tree = new tm.Counts(tinyTree());
const p = tree.predict("zzzzzzzz");
assert.deepEqual(p.steps.map(s => !!s.hit), [true,true,false,true,false,false,false,false,true]);
assert.equal(p.steps[8].hit.counts[8], 3);
close(p.p.reduce((a,b)=>a+b), 1);
close(p.p[8], (3+8/27*(8/11)**3)/11);
assert.equal(tree.predict("z").steps.length, 2);
assert.equal(tree.predict("zzzzzzzza").steps.length, 9);
assert.equal(tree.predict("a").steps.filter(s => s.hit).length, 1);
assert.throws(() => new tm.Counts(tinyTree().subarray(0, 120)));

function branch(hot) {
  return {next(i, k) {
    const scores = Array(27).fill(0);
    scores[(i+k+hot)%27] = 2;
    return tm.softmax(scores);
  }};
}
const session = new tm.Session(tree, branch(0), branch(1));
const before = session.set("zzzzzzzz");
session.set("azzz");
assert.equal(session.frames[0].prior, .5);
assert.deepEqual(session.set("zzzzzzzz"), before);
session.set("a".repeat(128));
assert.throws(() => session.push("a"));
assert.throws(() => session.set("AB"));
assert.equal(session.frames.length, 128);
assert.equal(session.set(""), undefined);
assert.equal(session.set(" ").prior, .5);
console.log("JavaScript checks passed for prompts, sampling, GELU, softmax, causal weights, packed tree and edits.");
