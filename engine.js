(() => {
  'use strict';
  window.qdAsset = async path => {
    if (window.__QD_FILES) {
      const data = window.__QD_FILES[path];
      if (!data) throw Error('离线资源缺失');
      return Uint8Array.fromBase64 ? Uint8Array.fromBase64(data).buffer :
        Uint8Array.from(atob(data), c=>c.charCodeAt(0)).buffer;
    }
    const r = await fetch('./'+path);
    if (!r.ok) throw Error('模型下载失败 ('+r.status+')');
    return r.arrayBuffer();
  };
  const labels = {
    Meta8:'Meta8 · 八头融合', Confidence:'固定置信度', Mori_Linear:'Mori · 线性阈值',
    Wait_MLP_history:'Wait MLP + 历史统计', Causal_GRU_history:'Causal GRU + 历史统计',
    Causal_GRU:'Causal GRU', Margin:'前两名概率差', Temperature:'温度校准',
    Fixed:'固定笔数', StopEns_All6:'六头融合', Meta6:'Meta6', Equal8:'八头等权',
    Wait_MLP:'Wait MLP', Causal_LSTM:'Causal LSTM', Causal_TCN:'Causal TCN',
    Causal_Transformer:'Causal Transformer', Causal_GRU_2step:'Causal GRU · 两步'
  };
  const models = ['ga','combo'].map(id=>({
    id, label:(id==='ga'?'G+A':'Combo')+' · Coord Transformer',
    strategies:Object.keys(labels).filter(k=>id==='ga'||!['Meta8','Meta6','Equal8'].includes(k)).map(k=>({
      id:k, label:labels[k], budgets:['k3','k2','k5','raw80']
        .filter(b=>!(k==='Fixed'&&b==='raw80'||['Meta8','Meta6','Equal8'].includes(k)&&b==='k5'))
        .map(b=>({id:b,label:b==='raw80'?'80% 置信度同预算':(k==='Fixed'?'固定 ':'对齐 ')+'k = '+b.slice(1)}))
    }))
  }));
  // Prune redundant pointer samples, independently for each finished stroke.
  function simplify(line) {
    const last = line.length-1;
    if (last<2) return line;
    const keep=new Set([0,last]), stack=[[0,last]];
    while (stack.length && keep.size<64) {
      const [a,b]=stack.pop(), [x,y]=line[a], dx=line[b][0]-x,dy=line[b][1]-y;
      let max=4, index=0;
      for(let j=a+1;j<b;j++){
        const u=line[j][0]-x,v=line[j][1]-y;
        const f=Math.max(0,Math.min(1,(u*dx+v*dy)/(dx*dx+dy*dy||1)));
        const d=(u-f*dx)**2+(v-f*dy)**2;
        if(d>max){max=d;index=j;}
      }
      if(index){keep.add(index);stack.push([a,index],[index,b]);}
    }
    return [...keep].sort((a,b)=>a-b).map(i=>line[i]);
  }
  function lookup({cfg,table},step,ids,gap){
    const v=Math.min(step,4), m=Math.min(4,Math.floor(5*gap)), a=v*345+ids[0];
    const keys=[5*v+m,a,(a*345+ids[1])*5+m];
    const rates=cfg.population.slice();
    let offset=0, count=0;
    for(let i=0;i<3;i++){
      let lo=offset,hi=offset+=cfg.levels[i];
      while(lo<hi){
        const mid=(lo+hi)>>>1;
        if(table[mid*5]<keys[i])lo=mid+1;else hi=mid;
      }
      const j=lo*5;
      count=lo<offset&&table[j]===keys[i]?table[j+1]:0;
      if(count)for(let z=0;z<3;z++)rates[z]=(table[j+2+z]+32*rates[z])/(count+32);
    }
    return new Float32Array([...rates,Math.log1p(count)/10]);
  }
  function infer(ctx,lines,prev){
    const {cfg,rec}=ctx, t=lines.length;
    const logits=rec.predict(lines);
    const ids=Array.from(logits.keys()).sort((a,b)=>logits[b]-logits[a]).slice(0,5);
    const max=logits[ids[0]];
    let sum=0, scaled=0;
    for(const l of logits){sum+=Math.exp(l-max);scaled+=Math.exp((l-max)/cfg.T);}
    const p=ids.map(i=>Math.fround(Math.exp(logits[i]-max)/sum));
    const gap=p[0]-p[1], mass=p.reduce((a,b)=>a+b), tail=Math.max(0,1-mass);
    const ent=-p.reduce((s,x)=>s+x*Math.log(Math.max(x,1e-7)),0)-tail*Math.log(Math.max(tail/340,1e-7));
    const same=prev?.ids[0]===ids[0], run=same?prev.run+1:1;
    const prior=ids.map(i=>{const j=(i*22+Math.min(t,21))*3;return cfg.prior.slice(j,j+3);});
    const mean=prior[0].map((_,j)=>p.reduce((s,x,i)=>s+x*prior[i][j],0)/mass);
    const base=new Float32Array([t/10,Math.log1p(t),p[0],p[1],gap,ent/6,+same,Math.min(run,10)/10,
      prev?p[0]-prev.p[0]:0,prev?gap-prev.gap:0,prev?(ent-prev.ent)/6:0,
      ...prior[0],...mean,...p,prev?p[ids.indexOf(prev.ids[0])]||0:p[0],
      prev?prev.p[prev.ids.indexOf(ids[0])]||0:p[0],+(prev?.ids[1]===ids[0])]);
    const hist=lookup(ctx,t,ids,gap);
    return {p,ids,ent,gap,run,base,hist,top:ids.map((i,j)=>({label:cfg.labels[i],prob:p[j]})),
      scores:{Fixed:t,Confidence:p[0],Margin:gap,Temperature:1/scaled,Mori_Linear:gap+cfg.mori*(t-1)}};
  }
  const ready=new Map();
  function prepare(id){
    if(!ready.has(id)){
      const task=Promise.all([CoordRecognizer.load(id),QDHeads.load(id),
        qdAsset('assets/policy_'+id+'.json'),qdAsset('assets/history_'+id+'.bin')])
        .then(([rec,heads,json,bin])=>{
          const cfg=JSON.parse(new TextDecoder().decode(json)),table=new Uint32Array(bin);
          if(table.length!==5*cfg.levels.reduce((x,y)=>x+y))throw Error('历史统计加载不完整');
          return {rec,heads,cfg,table,cache:[]};
        });
      ready.set(id,task);
      task.catch(()=>ready.delete(id));
    }
    return ready.get(id);
  }
  async function predict(strokes,{model,strategy,budget,simplified=false}){
    const ctx=await prepare(model), {cfg,cache,heads}=ctx;
    const threshold=strategy==='Fixed'?Number(budget.slice(1)):cfg.thresholds[strategy]?.[budget];
    if(!Number.isFinite(threshold))throw Error('该策略没有对应的预算');
    const lines=[],seq=[],history=[],frames=[];
    let count=0;
    for(let i=0;i<strokes.length;i++){
      const line=simplified?strokes[i]:simplify(strokes[i]);
      count+=line.length;
      if(count>640)throw Error('画面太复杂，请少画几笔');
      lines.push(line);
      const key=JSON.stringify(line);
      if(cache[i]?.key!==key){
        cache.length=i;
        const row=infer(ctx,lines,cache[i-1]);
        Object.assign(row.scores,heads.predict([...seq,row.base],[...history,row.hist]));
        for(const [name,weights] of Object.entries(cfg.weights)){
          let sum=0;
          for(const [head,w] of Object.entries(weights)){
            const [mu,sd]=cfg.norm[head];
            sum+=w*(row.scores[head]-mu)/sd;
          }
          row.scores[name]=sum;
        }
        cache.push({...row,key});
        if(i+1<strokes.length)await new Promise(resolve=>setTimeout(resolve,0));
      }
      const {base,hist,top,scores}=cache[i],score=scores[strategy];
      if(!Number.isFinite(score))throw Error('策略分数异常');
      seq.push(base);history.push(hist);
      frames.push({top,score,threshold,stop:score>=threshold});
    }
    return frames;
  }
  // Hand-authored demonstration paths. They go through the same pipeline as pointer input.
  function arc(x,y,r,ry=r,a=-1.57,b=4.72){
    return Array.from({length:49},(_,i)=>{
      const z=a+(b-a)*i/48;
      return [x+r*Math.cos(z)+1.4*Math.sin(3*z),y+ry*Math.sin(z)+1.1*Math.cos(5*z)];
    });
  }
  const examples=[
    {label:'自行车',strokes:[arc(55,165,40),arc(200,165,40),[[54,165],[97,106],[131,165],[54,165]],
      [[98,105],[174,105],[131,164]],[[201,166],[166,76],[194,72]],[[99,106],[88,85],[72,86],[110,84]]]},
    {label:'笑脸',strokes:[arc(126,126,98,97),[[89,91],[90,109]],[[159,90],[159,107]],arc(125,141,59,40,0.1,3.01)]},
    {label:'房子',strokes:[[[43,113],[47,218],[208,216],[208,114],[43,113]],[[29,114],[125,30],[220,115]],
      [[104,216],[104,157],[142,157],[143,217]],[[64,132],[64,160],[87,159],[86,133],[64,132]]]},
    {label:'太阳',strokes:[arc(128,127,55),...Array.from({length:10},(_,i)=>[72,108].map(r=>[128+r*Math.cos(.25+.628*i),127+r*Math.sin(.25+.628*i)]))]}
  ];
  window.QuickDrawEngine={async load(progress=()=>{}){
    progress('正在加载模型');
    await prepare('ga');
    return {models,examples,predict};
  }};
})();
