// CPU inference for course345/study/temporal51_stop3_nets.py.
// The layer state lives in each loaded instance. No training data is needed.
(() => {
  'use strict';
  const F = Float32Array;
  const WIDTH = 64;
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const silu = x => x * sigmoid(x);
  // GELU via the Abramowitz & Stegun 7.1.26 approximation of erf.
  function gelu(x) {
    const u = Math.abs(x) * Math.SQRT1_2;
    const t = 1 / (1 + 0.3275911 * u);
    const poly = (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t
                   - 0.284496736)*t + 0.254829592)*t;
    const e = 1 - poly * Math.exp(-u*u);
    return x * 0.5 * (x < 0 ? 1-e : 1+e);
  }

  function unpack(buffer) {
    const view = new DataView(buffer);
    if (view.getUint32(0) !== 0x51445331) throw Error('早停模型格式不正确');
    const bytes = view.getUint32(4, true);
    const index = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,8,bytes)));
    const groups = [];
    for (const [name, layers] of Object.entries(index)) {
      const weights = layers.map(layer => {
        const out = {};
        for (const [key, [offset, n]] of Object.entries(layer)) {
          out[key] = new F(buffer, 8+bytes+4*offset, n);
        }
        return out;
      });
      groups.push({name, weights});
    }
    if (groups.length !== 8 || groups.some(g => g.weights.length !== 3)) {
      throw Error('早停模型不完整');
    }
    return groups;
  }

  function norm(w, key, x) {
    const gamma = w[key+'.weight'], beta = w[key+'.bias'], d = x.length;
    let mean=0, variance=0;
    for (let i=0;i<d;i++) mean += x[i];
    mean /= d;
    for (let i=0;i<d;i++) variance += (x[i]-mean)**2;
    const inv = 1/Math.sqrt(variance/d + 1e-5);
    const y = new F(d);
    for (let i=0;i<d;i++) y[i] = (x[i]-mean)*inv*gamma[i]+beta[i];
    return y;
  }
  function affine(x, matrix, bias, activation) {
    const y = new F(bias.length);
    for (let row=0, k=0; row<y.length; row++) {
      let v = bias[row];
      for (let i=0;i<x.length;i++) v += x[i]*matrix[k++];
      y[row] = activation ? activation(v) : v;
    }
    return y;
  }
  function linear(w, key, x, activation) {
    return affine(x, w[key+'.weight'], w[key+'.bias'], activation);
  }
  function residual(target, delta) {
    for (let i=0;i<target.length;i++) target[i] += delta[i];
    return target;
  }

  function recurrent(w, state, x, lstm) {
    for (let l=0;l<2;l++) {
      const h = state['h'+l] ??= new F(WIDTH);
      const c = lstm ? (state['c'+l] ??= new F(WIDTH)) : null;
      const a = affine(x,w['rnn.weight_ih_l'+l],w['rnn.bias_ih_l'+l]);
      const b = affine(h,w['rnn.weight_hh_l'+l],w['rnn.bias_hh_l'+l]);
      // PyTorch gate order: GRU reset/update/new; LSTM input/forget/cell/output.
      for (let i=0;i<WIDTH;i++) {
        const first = sigmoid(a[i]+b[i]);
        const second = sigmoid(a[i+64]+b[i+64]);
        if (lstm) {
          c[i] = second*c[i] + first*Math.tanh(a[i+128]+b[i+128]);
          h[i] = sigmoid(a[i+192]+b[i+192])*Math.tanh(c[i]);
        } else {
          const next = Math.tanh(a[i+128]+first*b[i+128]);
          h[i] = (1-second)*next + second*h[i];
        }
      }
      x = h;
    }
    return x;
  }

  function tcn(w, state, x) {
    for (let l=0;l<3;l++) {
      const step = 1 << l;
      const path = 'blocks.'+l+'.';
      let y = x;
      for (let c=1;c<=2;c++) {
        const history = state[path+c] ??= [];
        const input = new F(3*WIDTH);
        input.set(norm(w, path+'norm'+c, y),2*WIDTH);
        if (history.length >= step) input.set(history[history.length-step], WIDTH);
        if (history.length >= step*2) input.set(history[history.length-2*step], 0);
        history.push(input.slice(2*WIDTH));
        if (history.length > 2*step) history.shift();
        y = linear(w, path+'conv'+c, input, silu);
      }
      x = residual(x,y);
    }
    return x;
  }

  function transformer(w, state, x, t) {
    if (t < 64) residual(x, w.pos.subarray(t*WIDTH,(t+1)*WIDTH));
    for (let l=0;l<2;l++) {
      const path = 'enc.layers.'+l+'.', att = path+'self_attn.';
      const history = state[l] ??= [];
      const qkv = affine(norm(w,path+'norm1',x),w[att+'in_proj_weight'],w[att+'in_proj_bias']);
      history.push(qkv);
      // One query against cached visible keys. The prefix never includes a future stroke.
      const out = new F(WIDTH), logits = new Float64Array(history.length);
      for (let h=0;h<WIDTH;h+=16) {
        let max = -Infinity;
        for (let j=0;j<history.length;j++) {
          const kv = history[j];
          let sum = 0;
          for (let i=h;i<h+16;i++) sum += qkv[i] * kv[i+64];
          logits[j] = sum*0.25;
          max = Math.max(max, logits[j]);
        }
        let denom = 0;
        for (let j=0;j<history.length;j++) {
          logits[j] = Math.exp(logits[j]-max);
          denom += logits[j];
        }
        for (let i=h;i<h+16;i++) {
          let v = 0;
          for (let j=0;j<history.length;j++) v += logits[j]*history[j][128+i];
          out[i] = v/denom;
        }
      }
      residual(x,linear(w,att+'out_proj',out));
      const hidden = linear(w,path+'linear1',norm(w,path+'norm2',x),gelu);
      residual(x,linear(w,path+'linear2',hidden));
    }
    return x;
  }

  function advance(name, w, state, x, t) {
    if (name.startsWith('Wait_MLP')) {
      x = linear(w,'net.1',norm(w,'net.0',x),silu);
      x = linear(w,'net.6',linear(w,'net.4',x,silu));
    } else {
      x = linear(w,'proj.1',norm(w,'proj.0',x),silu);
      if (name === 'Causal_TCN') x = tcn(w,state,x);
      else if (name === 'Causal_Transformer') x = transformer(w,state,x,t);
      else x = recurrent(w,state,x,name === 'Causal_LSTM');
      x = linear(w,'head.3',linear(w,'head.1',norm(w,'head.0',x),silu));
    }
    // Positive urgency means waiting is more likely to hurt than to help.
    const peak = Math.max(x[0],x[1],x[2]);
    const a = Math.exp(x[0]-peak), b = Math.exp(x[1]-peak), c = Math.exp(x[2]-peak);
    return (a-c)/(a+b+c);
  }

  function same(a,b) {
    for (let i=0;i<a.length;i++) if (a[i] !== b[i]) return false;
    return true;
  }
  function create(groups) {
    // Reuse exact prefixes across add, undo, re-evaluation, and policy changes.
    const cache = [];
    function reset() {
      cache.length = 0;
      for (const group of groups) group.states = group.weights.map(()=>({}));
    }
    reset();
    function predict(base,hist) {
      if (!base.length || base.length !== hist.length) throw Error('笔画特征数量错误');
      for (let i=0;i<Math.min(base.length,cache.length);i++) {
        if (!same(cache[i].base,base[i]) || !same(cache[i].hist,hist[i])) {
          reset();
          break;
        }
      }
      for (let i=cache.length;i<base.length;i++) {
        if (base[i].length !== 25 || hist[i].length !== 4) throw Error('笔画特征维度错误');
        const x = new F(47);
        x.set(base[i]);
        const enriched = x.slice();
        enriched.set(hist[i],43);
        const scores = {};
        for (const {name,weights,states} of groups) {
          const features = name.endsWith('_history') ? enriched : x;
          let total=0;
          for (let k=0;k<weights.length;k++) total+=advance(name,weights[k],states[k],features,i);
          scores[name] = Math.fround(total/weights.length);
        }
        cache.push({base:base[i].slice(), hist:hist[i].slice(), scores});
      }
      return {...cache[base.length-1].scores};
    }
    return {predict,reset};
  }
  window.QDHeads = {
    async load(modelId) {
      if (modelId !== 'ga' && modelId !== 'combo') throw Error('未知早停模型');
      return create(unpack(await window.qdAsset('assets/heads_'+modelId+'.bin')));
    }
  };
})();
