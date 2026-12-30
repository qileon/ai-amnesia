"use strict";
/* The browser network must give the same probabilities as PyTorch.
   Its weights are rounded to whole numbers, so small differences are expected. The
   answer may only change where the two highest probabilities were almost equal. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

globalThis.self = globalThis;
const docs = path.join(__dirname, "..", "docs");
for (const f of ["net", "base", ...Array.from({ length: 10 }, (_, d) => "digit" + d)]) require(path.join(docs, f + ".js"));
const expected = JSON.parse(fs.readFileSync(path.join(__dirname, "expected.json"), "utf8"));
const { base } = DEMO;
const images = AmnesiaNet.bytes(base.images);
const before = AmnesiaNet.load(base.net);

let worst = 0, other = 0, total = 0, widest = 0;
function compare(got, want) {
  got.forEach((p, i) => { worst = Math.max(worst, Math.abs(p - want[i])); });
  if (got.indexOf(Math.max(...got)) !== want.indexOf(Math.max(...want))) {
    const [first, second] = [...want].sort((a, b) => b - a);
    widest = Math.max(widest, first - second);
    other++;
  }
  total++;
}
for (let d = 0; d < 10; d++) {
  const nets = {};
  for (const n of ["never", "forgot"]) {
    nets[n] = AmnesiaNet.load(DEMO["digit" + d][n].net);
    nets[n + "New"] = AmnesiaNet.load(DEMO["digit" + d][n].newLast);
  }
  for (let i = 0; i < base.perDigit; i++) {
    const at = (d * base.perDigit + i) * 784;
    const pixels = images.subarray(at, at + 784);
    compare(AmnesiaNet.answer(before, AmnesiaNet.look(before, pixels)), expected[d].before[i]);
    for (const n of ["never", "forgot"]) {
      const seen = AmnesiaNet.look(nets[n], pixels);
      compare(AmnesiaNet.answer(nets[n], seen), expected[d][n][i]);
      compare(AmnesiaNet.answer(nets[n + "New"], seen), expected[d][n + "New"][i]);
    }
  }
}
console.log(`${total} answers, largest difference ${worst.toFixed(4)}, different digit ${other} times, widest gap there ${widest.toFixed(4)}`);
assert.ok(worst < 0.06, "probabilities differ from PyTorch");
assert.ok(widest < 0.02, "a clear answer differs from PyTorch");
