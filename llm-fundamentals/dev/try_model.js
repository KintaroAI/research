/* F00065. Frozen character inference. No browser APIs beyond atob and typed arrays. */
"use strict";
const TryModel = (() => {
  const alphabet = " abcdefghijklmnopqrstuvwxyz";
  const ids = Array.from(alphabet, c => c.charCodeAt(0));
  const D = 128, T = 128, HEAD = 32, switchRate = 1 / 256;

  function checkPrompt(text, empty = false) {
    if (typeof text !== "string" || /[^a-z ]/.test(text))
      throw new Error("Use lowercase a through z and ordinary spaces only.");
    if (!empty && !text.length) throw new Error("Start with a letter or a space.");
    if (text.length > T) throw new Error("Use at most 128 characters including spaces.");
  }

  function bytes(s) {
    const str = atob(s), array = new Uint8Array(str.length);
    for (let i = 0; i < array.length; i++) array[i] = str.charCodeAt(i);
    return array;
  }

  function weights(layout, raw) {
    const count = 562176;
    if (raw.length !== 4 * count) throw new Error("Invalid parameter count");
    const view = new DataView(raw.buffer, raw.byteOffset, raw.length);
    const data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = view.getFloat32(i * 4, true);
    const network = Object.create(null);
    let offset = 0;
    for (const [key, shape] of layout) {
      const n = shape.reduce((a, b) => a * b, 1);
      if (!Number.isSafeInteger(n) || n <= 0 || key in network) throw new Error("Invalid tensor");
      network[key] = data.subarray(offset, offset + n);
      offset += n;
    }
    if (offset !== count) throw new Error("Weights do not match tensor layout");
    return network;
  }

  // The largest key has eight base-27 digits, well below 2^53.
  class Counts {
    constructor(raw) {
      this.data = new DataView(raw.buffer, raw.byteOffset, raw.length);
      if (this.u32(0) !== 0x31584653 || this.u32(4) !== 1) throw new Error("Invalid SFX1 image");
      const sizes = Array.from({length: 9}, (_, i) => this.u32(4 + 4 * i));
      const n = sizes.reduce((a, b) => a + b);
      let key = 40, offset = 40 + 8 * n, word = offset + (n + 9) * 4;
      this.levels = sizes.map(size => {
        const level = {key, offset, word, size};
        key += size * 8;
        word += this.u32(offset + size * 4) * 4;
        offset += (size + 1) * 4;
        return level;
      });
      if (word !== raw.length) throw new Error("Inconsistent SFX1 length");
    }

    u32(i) { return this.data.getUint32(i, true); }

    match(depth, code) {
      const {key, offset, word, size} = this.levels[depth];
      let lo = 0, hi = size;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1, p = key + 8 * mid;
        const k = this.u32(p) + 4294967296 * this.u32(p + 4);
        if (k < code) lo = mid + 1;
        else if (k > code) hi = mid;
        else {
          const start = this.u32(offset + 4 * mid), end = this.u32(offset + 4 * (mid + 1));
          const counts = Array(27).fill(0);
          let total = 0;
          for (let i = start; i < end; i++) {
            const x = this.u32(word + 4 * i);
            counts[x & 31] = x >>> 5;
            total += x >>> 5;
          }
          return {counts, total, distinct: end - start};
        }
      }
      return null;
    }

    predict(text) {
      let p = Array(27).fill(1 / 27), key = 0, scale = 1;
      const steps = [];
      for (let depth = 0; depth <= Math.min(8, text.length); depth++) {
        if (depth) {
          key += scale * alphabet.indexOf(text[text.length - depth]);
          scale *= 27;
        }
        const hit = this.match(depth, key);
        if (hit) {
          const mass = 8 * hit.distinct;
          p = p.map((v, i) => (hit.counts[i] + mass * v) / (hit.total + mass));
        }
        steps.push({suffix: text.slice(text.length - depth), hit, p});
      }
      return {p, steps};
    }
  }

  // Gaussian CDF form of GELU. For |x| <= 8.5 evaluate exp(z²) * integral(exp(-t²),0,z)
  // by a series of same-sign terms with z=x/sqrt(2). Farther out the tail is tiny.
  function gelu(x) {
    if (Math.abs(x) > 8.5) return x > 0 ? x : 0;
    const xx = x * x;
    let sum = x, term = x;
    for (let d = 3; d < 401; d += 2) {
      term *= xx / d;
      const updated = sum + term;
      if (sum === updated) break;
      sum = updated;
    }
    return .5 * x * (1 + Math.sqrt(2 / Math.PI) * Math.exp(-.5 * xx) * sum);
  }

  function norm(x, scale, bias) {
    let m = 0, v = 0;
    for (let i = 0; i < D; i++) m += x[i];
    m /= D;
    for (let i = 0; i < D; i++) v += (x[i] - m) ** 2;
    const inv = 1 / Math.sqrt(v / D + 1e-5), out = new Float64Array(D);
    for (let i = 0; i < D; i++) out[i] = (x[i] - m) * inv * scale[i] + bias[i];
    return out;
  }

  function linear(x, matrix, bias) {
    const n = x.length, out = new Float64Array(matrix.length / n);
    let p = 0;
    for (let i = 0; i < out.length; i++) {
      let sum = 0;
      for (let j = 0; j < n; j++) sum += matrix[p++] * x[j];
      out[i] = sum + (bias ? bias[i] : 0);
    }
    return out;
  }

  function softmax(x) {
    let m = -Infinity, total = 0;
    for (let i = 0; i < x.length; i++) m = Math.max(m, x[i]);
    for (let i = 0; i < x.length; i++) total += x[i] = Math.exp(x[i] - m);
    for (let i = 0; i < x.length; i++) x[i] /= total;
    return x;
  }

  class Block {
    constructor(w, name) {
      this.mid = name === "mid";
      const weight = k => w[name + "." + k];
      this.ln = weight("ln.weight");
      this.b = weight("ln.bias");
      this.qkv = weight("qkv.weight");
      this.out = weight("out.weight");
      this.ln2 = weight("ln2.weight");
      this.b2 = weight("ln2.bias");
      this.up = weight(this.mid ? "ff.up.weight" : "ff.0.weight");
      this.down = weight(this.mid ? "ff.down.weight" : "ff.2.weight");
      this.upBias = weight("ff.0.bias");
      this.downBias = weight("ff.2.bias");
      this.keys = new Float64Array(T * D);
      this.values = new Float64Array(T * D);
    }

    next(x, pos) {
      const qkv = linear(norm(x, this.ln, this.b), this.qkv);
      this.keys.set(qkv.subarray(D, 2 * D), pos * D);
      this.values.set(qkv.subarray(2 * D), pos * D);
      const y = new Float64Array(D), attention = new Float64Array(pos + 1);
      for (let h = 0; h < D; h += HEAD) {
        for (let t = 0; t <= pos; t++) {
          let dot = 0;
          for (let j = h; j < h + HEAD; j++) dot += qkv[j] * this.keys[t * D + j];
          attention[t] = dot / Math.sqrt(HEAD);
        }
        softmax(attention);
        for (let t = 0; t <= pos; t++) {
          for (let j = h; j < h + HEAD; j++) y[j] += attention[t] * this.values[t * D + j];
        }
      }
      const residual = linear(y, this.out);
      for (let i = 0; i < D; i++) x[i] += residual[i];
      const a = linear(norm(x, this.ln2, this.b2), this.up, this.upBias);
      let squares = 0;
      for (let i = 0; i < a.length; i++) {
        a[i] = gelu(a[i]);
        squares += a[i] ** 2;
      }
      if (this.mid) {
        const inv = 1 / Math.sqrt(squares / 200 + 1e-8);
        for (let i = 0; i < a.length; i++) a[i] *= inv;
      }
      const delta = linear(a, this.down, this.downBias);
      for (let i = 0; i < D; i++) x[i] += delta[i];
    }
  }

  class Branch {
    constructor(w) {
      this.w = w;
      this.blocks = ["first", "mid", "last"].map(name => new Block(w, name));
    }
    next(index, pos) {
      const emb = this.w["embed.weight"], x = new Float64Array(D);
      for (let i = 0; i < D; i++) x[i] = emb[ids[index] * D + i] + this.w.pos[pos * D + i];
      for (const block of this.blocks) block.next(x, pos);
      const z = norm(x, this.w["norm.weight"], this.w["norm.bias"]);
      const logits = ids.map(id => {
        let score = 0;
        for (let i = 0; i < D; i++) score += z[i] * emb[id * D + i];
        return score;
      });
      return softmax(logits);
    }
  }

  function belief(previous, observed) {
    if (!previous) return {prior: .5, posterior: null};
    const saved = previous.prior * previous.saved[observed];
    const live = (1 - previous.prior) * previous.live[observed];
    const posterior = saved / (live + saved);
    return {prior: switchRate + (1 - 2 * switchRate) * posterior, posterior};
  }

  // A shared prefix can be reused exactly. Later keys and values are overwritten
  // before use. A different first character therefore always starts at 50/50.
  class Session {
    constructor(tree, live, saved) {
      this.tree = tree;
      this.live = live;
      this.saved = saved;
      this.text = "";
      this.frames = [];
    }

    truncate(text) {
      checkPrompt(text, true);
      let k = 0;
      while (k < text.length && this.text[k] === text[k]) k++;
      this.frames.length = k;
      this.text = this.text.slice(0, k);
      return k;
    }

    set(text) {
      const start = this.truncate(text);
      for (let k = start; k < text.length; k++) this.push(text[k]);
      return this.frames[this.frames.length - 1];
    }

    push(letter) {
      const t = this.frames.length, index = alphabet.indexOf(letter);
      if (index < 0 || letter.length !== 1 || t >= T) throw new Error("Invalid extension");
      const weights = belief(this.frames[t - 1], index);
      const live = this.live.next(index, t), saved = this.saved.next(index, t);
      const pair = live.map((v, j) => (1 - weights.prior) * v + weights.prior * saved[j]);
      this.text += letter;
      const {p: tree, steps} = this.tree.predict(this.text);
      const mix = tree.map((v, j) => .75 * v + .25 * pair[j]);
      const frame = {...weights, live, saved, pair, tree, mix, steps};
      this.frames.push(frame);
      return frame;
    }
  }

  function open(data) {
    const branch = name => new Branch(weights(data.layout, bytes(data[name])));
    return new Session(new Counts(bytes(data.tree)), branch("Live"), branch("Saved"));
  }

  function sample(p, random) {
    if (!(random >= 0 && random < 1)) throw new Error("Invalid random draw");
    let mass = 0;
    for (let i = 0; i < p.length; i++) if ((mass += p[i]) > random) return i;
    return p.length - 1;
  }

  return {alphabet, checkPrompt, open, sample, Session, Counts, belief, gelu, softmax};
})();
if (typeof module !== "undefined" && module.exports) module.exports = TryModel;
