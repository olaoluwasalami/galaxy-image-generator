/* Reconstructed original GalaxyGAN inference graph, using its unmodified float32 weights. */
(() => {
  "use strict";
  let weights;
  let loading;
  const expected = {
    "dense_6/kernel": [100, 65536],
    "conv2d_transpose_12/kernel": [5, 5, 128, 256],
    "conv2d_transpose_13/kernel": [5, 5, 128, 128],
    "conv2d_transpose_14/kernel": [5, 5, 64, 128],
    "conv2d_transpose_15/kernel": [5, 5, 3, 64],
  };
  [65536, 128, 128, 64].forEach((size, i) => {
    for (const field of ["gamma", "beta", "moving_mean", "moving_variance"])
      expected[`batch_normalization_${i + 12}/${field}`] = [size];
  });
  const swish = x => tf.mul(x, tf.sigmoid(x));
  const bn = (x, name) => tf.batchNorm(
    x, weights[name + "/moving_mean"], weights[name + "/moving_variance"],
    weights[name + "/beta"], weights[name + "/gamma"], 0.001
  );
  const conv = (x, i, size, channels) => tf.conv2dTranspose(
    x, weights[`conv2d_transpose_${i}/kernel`], [1, size, size, channels], 2, "same"
  );

  async function load() {
    if (weights) return tf.getBackend();
    if (loading) return loading;
    loading = (async () => {
      // Prefer accelerated browser inference; CPU remains a functional fallback.
      try {
        if (!await tf.setBackend("webgl")) throw new Error("WebGL unavailable");
        await tf.ready();
      } catch (_) {
        await tf.setBackend("cpu");
        await tf.ready();
      }
      const response = await fetch("./model/model.json");
      if (!response.ok) throw new Error("Model manifest could not be loaded.");
      const manifest = await response.json();
      const candidate = await tf.io.loadWeights(manifest.weightsManifest, "./model");
      try {
        for (const [name, shape] of Object.entries(expected)) {
          const t = candidate[name];
          if (!t || t.dtype !== "float32" || t.shape.join(",") !== shape.join(","))
            throw new Error("Model weights are incomplete or incompatible: " + name);
        }
      } catch (e) {
        tf.dispose(Object.values(candidate));
        throw e;
      }
      weights = candidate;
      return tf.getBackend();
    })();
    try { return await loading; }
    finally { loading = undefined; }
  }

  function predict(vector) {
    if (!weights) throw new Error("Model is not ready.");
    if (vector.length !== 100 || !vector.every(Number.isFinite))
      throw new Error("Expected 100 finite latent values.");
    return tf.tidy(() => {
      let x = tf.tensor2d(vector, [1, 100], "float32");
      x = bn(swish(tf.matMul(x, weights["dense_6/kernel"])), "batch_normalization_12");
      x = x.reshape([1, 16, 16, 256]);
      x = bn(swish(conv(x, 12, 32, 128)), "batch_normalization_13");
      x = bn(swish(conv(x, 13, 64, 128)), "batch_normalization_14");
      x = bn(swish(conv(x, 14, 128, 64)), "batch_normalization_15");
      return tf.tanh(conv(x, 15, 256, 3)).reshape([256, 256, 3]);
    });
  }

  // Seeded Mulberry32 PRNG and Box–Muller normal sampler.
  // This browser PRNG is intentionally independent of NumPy's generator.
  function normalSampler(seed) {
    let state = seed >>> 0;
    const uniform = () => {
      state = (state + 0x6D2B79F5) | 0;
      let z = Math.imul(state ^ (state >>> 15), state | 1);
      z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
    return () => Float32Array.from({ length: 100 }, () =>
      Math.sqrt(-2 * Math.log(Math.max(uniform(), 1 / 4294967296))) *
      Math.cos(2 * Math.PI * uniform())
    );
  }

  async function imageData(vector) {
    const y = predict(vector);
    try {
      const values = await y.data();
      const rgba = new Uint8ClampedArray(256 * 256 * 4);
      for (let i = 0, j = 0; i < values.length; i += 3, j += 4) {
        if (![values[i], values[i + 1], values[i + 2]].every(Number.isFinite))
          throw new Error("Model returned an invalid pixel.");
        rgba[j] = Math.round((values[i] + 1) * 127.5);
        rgba[j + 1] = Math.round((values[i + 1] + 1) * 127.5);
        rgba[j + 2] = Math.round((values[i + 2] + 1) * 127.5);
        rgba[j + 3] = 255;
      }
      return new ImageData(rgba, 256, 256);
    } finally { y.dispose(); }
  }

  window.GalaxyModel = { load, predict, normalSampler, imageData };
})();
