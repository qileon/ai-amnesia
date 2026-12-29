/* The same small network as in amnesia/net.py, for one image at a time. */
(function (root) {
  "use strict";

  function bytes(b64) {
    var text = atob(b64);
    var out = new Uint8Array(text.length);
    for (var i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
    return out;
  }

  function unpack(packed) {
    if (packed.f32) return new Float32Array(bytes(packed.f32).buffer);
    var whole = new Int8Array(bytes(packed.i8).buffer);
    var scale = new Float32Array(bytes(packed.scale).buffer);
    var size = whole.length / scale.length;
    var out = new Float32Array(whole.length);
    for (var i = 0; i < whole.length; i++) out[i] = whole[i] * scale[(i / size) | 0];
    return out;
  }

  function load(packed) {
    var net = {};
    Object.keys(packed).forEach(function (name) { net[name] = unpack(packed[name]); });
    return net;
  }

  /* 3x3 filters with a border of zeros, then the largest value of every 2x2 square. */
  function convPool(input, channels, size, weights, bias) {
    var filters = bias.length;
    var half = size / 2;
    var wide = size + 2;
    var padded = new Float32Array(channels * wide * wide);
    var c, y, x;
    for (c = 0; c < channels; c++) {
      for (y = 0; y < size; y++) {
        var from = (c * size + y) * size;
        padded.set(input.subarray(from, from + size), (c * wide + y + 1) * wide + 1);
      }
    }
    var out = new Float32Array(filters * half * half);
    var map = new Float32Array(size * size);
    for (var f = 0; f < filters; f++) {
      map.fill(bias[f]);
      for (c = 0; c < channels; c++) {
        var w = (f * channels + c) * 9;
        for (var k = 0; k < 9; k++) {
          var value = weights[w + k];
          var start = (c * wide + ((k / 3) | 0)) * wide + (k % 3);
          for (y = 0; y < size; y++) {
            for (x = 0; x < size; x++) map[y * size + x] += value * padded[start + y * wide + x];
          }
        }
      }
      for (y = 0; y < half; y++) {
        for (x = 0; x < half; x++) {
          var a = 2 * y * size + 2 * x;
          out[(f * half + y) * half + x] = Math.max(0, map[a], map[a + 1], map[a + size], map[a + size + 1]);
        }
      }
    }
    return out;
  }

  function layer(input, weights, bias) {
    var out = new Float32Array(bias.length);
    for (var o = 0; o < out.length; o++) {
      var sum = bias[o];
      var row = o * input.length;
      for (var i = 0; i < input.length; i++) sum += weights[row + i] * input[i];
      out[o] = sum;
    }
    return out;
  }

  /* Everything before the last layer. pixels: 784 values from 0 to 255. */
  function look(net, pixels) {
    var x = new Float32Array(784);
    for (var i = 0; i < 784; i++) x[i] = pixels[i] / 255;
    x = convPool(x, 1, 28, net["conv1.w"], net["conv1.b"]);
    x = convPool(x, 16, 14, net["conv2.w"], net["conv2.b"]);
    return layer(x, net["hidden.w"], net["hidden.b"]).map(function (v) { return v > 0 ? v : 0; });
  }

  /* The last layer: ten probabilities. */
  function answer(last, seen) {
    var scores = layer(seen, last["out.w"], last["out.b"]);
    var top = Math.max.apply(null, scores);
    var sum = 0;
    var out = Array.from(scores, function (s) { var e = Math.exp(s - top); sum += e; return e; });
    return out.map(function (e) { return e / sum; });
  }

  root.AmnesiaNet = { bytes: bytes, load: load, look: look, answer: answer };
})(typeof self !== "undefined" ? self : globalThis);
