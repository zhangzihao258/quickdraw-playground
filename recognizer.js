// Pure JS inference for study/seq_fast.py. Only the supplied prefix is visible.
(() => {
  'use strict';
  const WIDTH = 128, HEADS = 4, DIM = WIDTH / HEADS;
  const f32 = Math.fround;

  function unpack(buffer, modelId) {
    if (buffer.byteLength !== 3189356) throw new Error('识别器权重文件长度异常');
    const header = new DataView(buffer);
    if (header.getUint32(0, false) !== 0x51444331 ||
        header.getUint32(4, true) !== (modelId === 'ga' ? 1 : 2)) {
      throw new Error('识别器权重版本或模型不匹配');
    }
    let offset = 8;
    function take(size) {
      const a = new Float32Array(buffer, offset, size);
      offset += size * 4;
      return a;
    }
    const norm = (width = WIDTH) => ({weight: take(width), bias: take(width)});
    const layer = (src, dst) => ({weight: take(src * dst), bias: take(dst), src, dst});
    const model = {
      inv: take(64),
      embed: layer(12, 128), embedNorm: norm(),
      blocks: Array.from({length: 4}, () => ({
        qNorm: norm(), qkv: layer(128, 384), proj: layer(128, 128),
        mlpNorm: norm(), expand: layer(128, 384), reduce: layer(384, 128)
      })),
      norm: norm(), headNorm: norm(384), head: layer(384, 345)
    };
    if (offset !== buffer.byteLength) throw new Error('识别器权重布局不匹配');
    return model;
  }

  function features(strokes) {
    if (!Array.isArray(strokes) || !strokes.length) throw new Error('请先画一笔');
    let count = 0, lx = Infinity, ly = Infinity, hx = -Infinity, hy = -Infinity;
    for (const stroke of strokes) {
      if (!Array.isArray(stroke) || !stroke.length) throw new Error('笔画不能为空');
      count += stroke.length;
      for (const [x, y] of stroke) {
        if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error('无效笔画坐标');
        lx = Math.min(lx, x); ly = Math.min(ly, y);
        hx = Math.max(hx, x); hy = Math.max(hy, y);
      }
    }
    const scale = Math.max(1, hx - lx, hy - ly);
    const out = new Float32Array(count * 12);
    let p = 0, prevX = 0, prevY = 0;
    for (let s = 0; s < strokes.length; s++) {
      const stroke = strokes[s];
      for (let i = 0; i < stroke.length; i++) {
        const x = f32((2 * stroke[i][0] - lx - hx) / scale);
        const y = f32((2 * stroke[i][1] - ly - hy) / scale);
        const dx = p ? f32(x - prevX) : 0, dy = p ? f32(y - prevY) : 0;
        out[p] = x;
        out[p + 1] = y;
        if (i === 0) {
          out[p + 4] = dx;
          out[p + 5] = dy;
          out[p + 9] = 1;
        } else {
          const distance = f32(Math.sqrt(f32(f32(dx * dx) + f32(dy * dy))));
          out[p + 2] = dx;
          out[p + 3] = dy;
          out[p + 6] = dx / Math.max(distance, 1e-6);
          out[p + 7] = dy / Math.max(distance, 1e-6);
          out[p + 8] = distance;
        }
        out[p + 10] = Number(i === stroke.length - 1);
        out[p + 11] = (s + 1) / strokes.length;
        prevX = x; prevY = y;
        p += 12;
      }
    }
    return out;
  }

  // Compute four input rows per weight load. The weights are in PyTorch's
  // [output, input] order. The scalar path also handles the last classifier.
  function linear(x, {weight, bias, src, dst}) {
    const rows = x.length / src;
    const y = new Float32Array(rows * dst);
    let r = 0;
    for (; r + 3 < rows; r += 4) {
      for (let col = 0; col < dst; col++) {
        let a = bias[col], b = a, c = a, d = a;
        const start = r * src, w = col * src;
        for (let i = 0; i < src; i++) {
          const v = weight[w+i], j = start+i;
          a += v*x[j];
          b += v*x[j+src];
          c += v*x[j+2*src];
          d += v*x[j+3*src];
        }
        let j = r * dst + col;
        y[j] = a; y[j+dst] = b; y[j+2*dst] = c; y[j+3*dst] = d;
      }
    }
    for (; r < rows; r++) {
      for (let col = 0; col < dst; col++) {
        const start = r * src, w = col * src;
        let sum = bias[col];
        for (let i = 0; i < src; i++) sum += weight[w+i]*x[start+i];
        y[r*dst+col] = sum;
      }
    }
    return y;
  }

  function norm(x, {weight, bias}) {
    const width = weight.length, y = new Float32Array(x.length);
    for (let start = 0; start < x.length; start += width) {
      let mean = 0, variance = 0;
      for (let j = 0; j < width; j++) mean += x[start+j];
      mean /= width;
      for (let j = 0; j < width; j++) variance += (x[start+j] - mean) ** 2;
      const inv = 1 / Math.sqrt(variance / width + 1e-5);
      for (let j = 0; j < width; j++) {
        y[start+j] = (x[start+j] - mean) * inv * weight[j] + bias[j];
      }
    }
    return y;
  }

  function gelu(x) {
    // Gaussian CDF approximation with absolute error < 8e-8.
    for (let i = 0; i < x.length; i++) {
      const v = x[i], t = 1 / (1 + 0.2316419 * Math.abs(v));
      const tail = 0.3989422804014327 * Math.exp(-0.5*v*v) * t *
        (0.319381530+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
      x[i] = v * (v < 0 ? tail : 1 - tail);
    }
    return x;
  }

  function attention(qkv, n) {
    const stride = 3 * WIDTH;
    const factors = new Float64Array(n), acc = new Float64Array(DIM);
    const out = new Float32Array(n*WIDTH);
    const scale = 1 / Math.sqrt(DIM);
    for (let row = 0; row < n; row++) {
      for (let h = 0; h < WIDTH; h += DIM) {
        const q = stride*row+h;
        let max = -Infinity;
        for (let j = 0; j < n; j++) {
          let s = 0;
          const k = stride*j+WIDTH+h;
          for (let a = 0; a < DIM; a++) s += qkv[q+a]*qkv[k+a];
          factors[j] = s*scale;
          max = Math.max(max, factors[j]);
        }
        let denom = 0;
        acc.fill(0);
        for (let j = 0; j < n; j++) {
          const v = stride*j+2*WIDTH+h;
          const weight = Math.exp(factors[j]-max);
          denom += weight;
          for (let a = 0; a < DIM; a++) acc[a] += weight*qkv[v+a];
        }
        for (let a = 0; a < DIM; a++) out[row*WIDTH+h+a] = acc[a]/denom;
      }
    }
    return out;
  }

  function predict(model, strokes) {
    const x = features(strokes);
    const n = x.length / 12;
    let hidden = gelu(norm(linear(x, model.embed), model.embedNorm));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < 64; j++) {
        const phase = f32(i * model.inv[j]);
        hidden[i*WIDTH+j] += f32(Math.sin(phase));
        hidden[i*WIDTH+j+64] += f32(Math.cos(phase));
      }
    }
    for (const block of model.blocks) {
      const qkv = linear(norm(hidden, block.qNorm), block.qkv);
      const proj = linear(attention(qkv,n), block.proj);
      for (let j = 0; j < hidden.length; j++) hidden[j] += proj[j];
      const residual = linear(gelu(linear(norm(hidden, block.mlpNorm), block.expand)), block.reduce);
      for (let j = 0; j < hidden.length; j++) hidden[j] += residual[j];
    }
    hidden = norm(hidden, model.norm);
    const pooled = new Float32Array(3 * WIDTH);
    pooled.set(hidden.subarray((n-1)*WIDTH));
    for (let j = 0; j < WIDTH; j++) {
      let sum = 0, peak = -Infinity;
      for (let i = j; i < hidden.length; i += WIDTH) {
        sum += hidden[i];
        peak = Math.max(peak, hidden[i]);
      }
      pooled[WIDTH+j] = sum / n;
      pooled[2*WIDTH+j] = peak;
    }
    return linear(norm(pooled, model.headNorm), model.head);
  }

  const cache = new Map();
  window.CoordRecognizer = {
    async load(id) {
      if (id !== 'ga' && id !== 'combo') throw new Error('未知识别模型');
      if (!cache.has(id)) {
        const task = Promise.resolve(window.qdAsset('assets/coord_'+id+'.bin')).then(data => {
          const model = unpack(data, id);
          return { predict: strokes => predict(model, strokes) };
        });
        cache.set(id, task);
        task.catch(() => cache.delete(id));
      }
      return cache.get(id);
    }
  };
})();
