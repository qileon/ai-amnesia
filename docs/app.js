(function () {
  "use strict";

  var Net = self.AmnesiaNet;
  var base = self.DEMO.base;
  var images = Net.bytes(base.images);
  var before = Net.load(base.net);
  var WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
  var KEYS = ["before", "forgot", "never"];

  var state = { digit: 7, swapped: false, picked: 0, pixels: null, nets: null, seen: null };
  var ready = {};

  function el(id) { return document.getElementById(id); }

  function make(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function percent(p) {
    if (p > 0.995 && p < 1) return "99%";
    if (p > 0 && p < 0.005) return "<1%";
    return Math.round(p * 100) + "%";
  }

  function a(digit) { return (digit === 8 ? "an " : "a ") + digit; }

  function names() {
    return { before: "Before", forgot: "Trained to forget " + state.digit, never: "Never saw " + a(state.digit) };
  }

  function picture(digit, i) {
    var at = (digit * base.perDigit + i) * 784;
    return images.subarray(at, at + 784);
  }

  function best(p) { return p.indexOf(Math.max.apply(null, p)); }

  /* The networks of a digit are loaded when somebody asks for them. */
  function loadDigit(digit, then) {
    if (ready[digit]) { then(); return; }
    var script = document.createElement("script");
    script.src = "digit" + digit + ".js";
    script.onload = function () {
      var data = self.DEMO["digit" + digit];
      var nets = { before: { net: before, last: before, newLast: before, read: base.read[digit], readNew: base.read[digit] } };
      ["forgot", "never"].forEach(function (k) {
        var net = Net.load(data[k].net);
        nets[k] = { net: net, last: net, newLast: Net.load(data[k].newLast), read: data[k].read, readNew: data[k].readNew };
      });
      /* What each network sees in the twelve pictures; the last layer comes later. */
      var seen = {};
      KEYS.forEach(function (k) {
        seen[k] = [];
        for (var i = 0; i < base.perDigit; i++) seen[k].push(Net.look(nets[k].net, picture(digit, i)));
      });
      ready[digit] = { nets: nets, seen: seen };
      then();
    };
    script.onerror = function () {
      script.remove();
      el("reading").textContent = "The networks for this digit could not be loaded. Check your connection and pick the digit again.";
    };
    document.head.appendChild(script);
  }

  function answerOf(key, seen) {
    var n = state.nets[key];
    return Net.answer(state.swapped ? n.newLast : n.last, seen);
  }

  function drawTable() {
    var table = el("table");
    var title = names();
    table.textContent = "";
    var top = make("div", "row pictures");
    top.appendChild(make("span", "name"));
    for (var i = 0; i < base.perDigit; i++) top.appendChild(pictureButton(i));
    top.appendChild(make("span", "share", "right, of " + base.count[state.digit].toLocaleString("en") + " test images"));
    table.appendChild(top);
    KEYS.forEach(function (k) {
      var row = make("div", "row");
      row.appendChild(make("span", "name", title[k]));
      state.seen[k].forEach(function (seen) {
        var said = best(answerOf(k, seen));
        row.appendChild(make("span", "cell" + (said === state.digit ? " known" : ""), said));
      });
      var n = state.nets[k];
      row.appendChild(make("span", "share", ((state.swapped ? n.readNew : n.read) * 100).toFixed(1) + "%"));
      table.appendChild(row);
    });
  }

  function pictureButton(i) {
    var button = make("button", "picture");
    button.type = "button";
    button.setAttribute("aria-label", "Picture " + (i + 1) + " of " + (state.digit === 8 ? "an " : "a ") + WORDS[state.digit]);
    button.setAttribute("aria-pressed", String(state.picked === i));
    var canvas = make("canvas");
    canvas.width = canvas.height = 28;
    paint(canvas.getContext("2d"), picture(state.digit, i));
    button.appendChild(canvas);
    button.addEventListener("click", function () { pickPicture(i); markPicked(); });
    return button;
  }

  function markPicked() {
    document.querySelectorAll(".picture").forEach(function (b, i) {
      b.setAttribute("aria-pressed", String(i === state.picked));
    });
  }

  function paint(ctx, pixels) {
    var image = ctx.createImageData(28, 28);
    for (var i = 0; i < 784; i++) {
      image.data[4 * i] = image.data[4 * i + 1] = image.data[4 * i + 2] = pixels[i];
      image.data[4 * i + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }

  function explain() {
    var d = state.digit;
    var n = state.nets;
    var text;
    if (state.swapped) {
      text = "With a new last layer, the network that was trained to forget recognises " + (n.forgot.readNew * 100).toFixed(1) +
        "% of the test images of " + a(d) + ". The network that never saw " + a(d) + " gets " + (n.never.readNew * 100).toFixed(1) + "%.";
      text += n.forgot.readNew > n.never.readNew
        ? " So the layers that stayed the same still tell " + a(d) + " apart better than a network that never saw one."
        : " For this digit, the test finds nothing that is left.";
    } else {
      text = "None of the " + base.count[d].toLocaleString("en") + " test images is recognised as " + a(d) + " by the last two networks. Going by the answers alone, the " + d + " is gone.";
    }
    el("reading").textContent = text;
  }

  var barNodes = {};

  function buildBars() {
    var box = el("bars");
    KEYS.forEach(function (k) {
      var part = make("div");
      var nodes = { title: make("h3"), said: make("p", "said"), rows: [] };
      part.appendChild(nodes.title);
      part.appendChild(nodes.said);
      for (var d = 0; d < 10; d++) {
        var row = make("div", "bar");
        var track = make("i");
        var fill = make("b");
        var value = make("span");
        track.appendChild(fill);
        row.appendChild(make("span", "", d));
        row.appendChild(track);
        row.appendChild(value);
        part.appendChild(row);
        nodes.rows.push({ row: row, fill: fill, value: value });
      }
      box.appendChild(part);
      barNodes[k] = nodes;
    });
  }

  function drawBars() {
    var title = names();
    KEYS.forEach(function (k) {
      var nodes = barNodes[k];
      var p = state.pixels ? answerOf(k, Net.look(state.nets[k].net, state.pixels)) : null;
      nodes.title.textContent = title[k];
      nodes.said.textContent = p ? "Answers " + best(p) + ", " + percent(Math.max.apply(null, p)) + " sure" : "";
      nodes.rows.forEach(function (r, d) {
        r.row.classList.toggle("forgotten", d === state.digit);
        r.fill.style.width = p ? p[d] * 100 + "%" : "0";
        r.value.textContent = p ? percent(p[d]) : "";
      });
    });
  }

  function refresh() { drawTable(); explain(); drawBars(); }

  function chooseDigit(digit) {
    document.querySelectorAll("#digits button").forEach(function (b, d) {
      b.setAttribute("aria-pressed", String(d === digit));
    });
    state.wanted = digit;
    loadDigit(digit, function () {
      if (state.wanted !== digit) return;
      state.digit = digit;
      state.nets = ready[digit].nets;
      state.seen = ready[digit].seen;
      if (state.picked !== null) pickPicture(state.picked, true);
      refresh();
    });
  }

  /* Drawing */
  var pad = el("pad");
  var ctx = pad.getContext("2d", { willReadFrequently: true });
  var last = null;
  var waiting = false;

  function clearPad() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, 280, 280);
  }

  function pickPicture(i, quiet) {
    state.picked = i;
    state.pixels = picture(state.digit, i);
    var small = make("canvas");
    small.width = small.height = 28;
    paint(small.getContext("2d"), state.pixels);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(small, 0, 0, 280, 280);
    if (!quiet) drawBars();
  }

  /* Like the training images: the digit fits in 20x20 and its centre of mass is in the middle. */
  function readPad() {
    var data = ctx.getImageData(0, 0, 280, 280).data;
    var x0 = 280, y0 = 280, x1 = -1, y1 = -1, x, y;
    for (y = 0; y < 280; y++) {
      for (x = 0; x < 280; x++) {
        if (data[4 * (y * 280 + x)] > 20) {
          x0 = Math.min(x0, x); x1 = Math.max(x1, x);
          y0 = Math.min(y0, y); y1 = Math.max(y1, y);
        }
      }
    }
    if (x1 < 0) return null;
    var w = x1 - x0 + 1, h = y1 - y0 + 1;
    var scale = 20 / Math.max(w, h);
    var sw = Math.max(1, Math.round(w * scale)), sh = Math.max(1, Math.round(h * scale));
    var small = make("canvas");
    small.width = small.height = 28;
    var s = small.getContext("2d", { willReadFrequently: true });
    s.imageSmoothingQuality = "high";
    s.drawImage(pad, x0, y0, w, h, 0, 0, sw, sh);
    var part = s.getImageData(0, 0, 28, 28).data;
    var mass = 0, mx = 0, my = 0;
    for (var i = 0; i < 784; i++) {
      mass += part[4 * i];
      mx += part[4 * i] * (i % 28);
      my += part[4 * i] * ((i / 28) | 0);
    }
    if (!mass) return null;
    var dx = Math.min(28 - sw, Math.max(0, Math.round(13.5 - mx / mass)));
    var dy = Math.min(28 - sh, Math.max(0, Math.round(13.5 - my / mass)));
    var pixels = new Uint8Array(784);
    for (y = 0; y < sh; y++) {
      for (x = 0; x < sw; x++) pixels[(y + dy) * 28 + x + dx] = part[4 * (y * 28 + x)];
    }
    return pixels;
  }

  function place(event) {
    var box = pad.getBoundingClientRect();
    return { x: (event.clientX - box.left) * 280 / box.width, y: (event.clientY - box.top) * 280 / box.height };
  }

  function stroke(from, to) {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 22;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(function () {
      waiting = false;
      state.pixels = readPad();
      if (state.nets) drawBars();
    });
  }

  pad.addEventListener("pointerdown", function (event) {
    if (state.picked !== null) { state.picked = null; markPicked(); clearPad(); }
    pad.setPointerCapture(event.pointerId);
    last = place(event);
    stroke(last, last);
  });
  pad.addEventListener("pointermove", function (event) {
    if (!last) return;
    var now = place(event);
    stroke(last, now);
    last = now;
  });
  ["pointerup", "pointercancel"].forEach(function (name) {
    pad.addEventListener(name, function () { last = null; });
  });
  el("clear").addEventListener("click", function () {
    clearPad();
    state.picked = null;
    state.pixels = null;
    markPicked();
    if (state.nets) drawBars();
  });
  el("swap").addEventListener("change", function (event) {
    state.swapped = event.target.checked;
    if (state.nets) refresh();
  });

  for (var d = 0; d < 10; d++) {
    (function (digit) {
      var button = make("button", "", digit);
      button.type = "button";
      button.addEventListener("click", function () { chooseDigit(digit); });
      el("digits").appendChild(button);
    })(d);
  }
  el("swap").checked = false;
  clearPad();
  buildBars();
  chooseDigit(7);
})();
