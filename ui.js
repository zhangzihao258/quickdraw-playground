(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const pad = $('pad'), model = $('model'), strategy = $('strategy');
  const budget = $('budget'), mode = $('mode'), timeline = $('timeline');
  const MAX_STROKES = 40;
  let engine = null, strokes = [], frames = [], examples = [], nextExample = 0;
  let drawing = null, pointer = null, view = -1, finished = false;
  let busy = false, failed = false, revision = 0, workQueued = false;
  let animation = 0;
  let field = [255,255];
  const scaleFor = (w,h) => Math.min(w / field[0], h / field[1]);
  const make = (tag, cls, text) => {
    const el = document.createElement(tag);
    el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const percent = p => (p * 100).toFixed(1) + '%';
  const scores = Array.from({length:5}, (_,n) => {
    const li = make('li',''), name = make('div','name'), val = make('div','percent');
    const track = make('div','track'), fill = make('div','fill');
    track.append(fill);
    li.append(make('span','rank',n+1), name, val, track);
    $('scores').append(li);
    return {li,name,val,fill};
  });

  function state(msg, tone='ready') {
    $('state').textContent = msg;
    $('state').dataset.tone = tone;
  }
  function notice(msg='', retry=false) {
    $('notice').hidden = !msg;
    $('message').textContent = msg;
    $('retry').hidden = !retry;
  }
  function options(select, items, prefer) {
    select.replaceChildren(...items.map(o => new Option(o.label, o.id)));
    if (items.some(o => String(o.id) === prefer)) select.value = prefer;
    select.disabled = items.length <= 1;
    select.title = select.selectedOptions[0]?.text || '';
  }
  const selection = (select, items) => items.find(o => String(o.id) === select.value) || items[0];
  function setChoices(first=false) {
    const choices = selection(model, engine.models).strategies;
    options(strategy, choices, first ? 'Meta8' : strategy.value);
    const budgets = selection(strategy, choices).budgets || [];
    options(budget, budgets.length ? budgets : [{id:'',label:'默认'}], first ? 'k3' : budget.value || 'k3');
    model.title = model.selectedOptions[0].text;
    const k=budget.value.slice(1);
    const cost={k2:'1.85',k3:'2.56',k5:'3.56',raw80:model.value==='ga'?'3.55':'3.50'}[budget.value];
    const reference=budget.value==='raw80'?'置信度达到 80% 就交卷':'最多看 '+k+' 笔';
    const note = strategy.value==='Fixed' ? '画到指定笔数时交卷。' :
      '按「'+reference+'」在校准集上的平均用量设定预算（约 '+cost+' 笔），单幅画可多看或少看。';
    document.querySelector('footer').textContent = note+'交卷后可继续画，AI 会保留第一次交卷的答案。';
  }

  function paint(canvas, paths, preview=false) {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(3,window.devicePixelRatio || 1);
    const width = preview ? 60 : rect.width, height = preview ? 60 : rect.height;
    const w = Math.round(width*ratio), h = Math.round(height*ratio);
    if (!w || !h) return;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(1,0,0,1,0,0);
    ctx.clearRect(0,0,w,h);
    const scale = preview ? 0.9*Math.min(w,h)/255 : scaleFor(w,h);
    ctx.setTransform(scale,0,0,scale,(w-255*scale)/2,(h-255*scale)/2);
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.lineWidth = preview ? 7 : Math.max(2.25,Math.min(4.5, 4.6*ratio/scale));
    for (const path of paths) {
      if (!path.length) continue;
      ctx.strokeStyle = ctx.fillStyle = '#142d29';
      ctx.beginPath();
      ctx.moveTo(...path[0]);
      for (let p = 1; p < path.length; p++) ctx.lineTo(...path[p]);
      if (path.length === 1) {
        ctx.arc(...path[0],ctx.lineWidth/2,0,Math.PI*2);
        ctx.fill();
      } else ctx.stroke();
    }
  }
  function repaint() {
    const current = view >= 0 ? strokes.slice(0,view+1) : strokes;
    paint(pad,drawing ? [...current,drawing] : current);
    $('empty').hidden = Boolean(drawing || strokes.length);
  }
  function requestPaint() {
    if (!animation) animation = requestAnimationFrame(() => { animation=0; repaint(); });
  }
  function updateButtons() {
    $('undo').disabled = $('clear').disabled = !strokes.length;
    $('finish').disabled = !strokes.length;
    $('finishText').textContent = finished ? '再画一张' : '完成绘制';
    $('live').hidden = view < 0;
    pad.classList.toggle('readonly',finished || view>=0);
  }

  // A prefix can cross the threshold again. Only the first crossing counts.
  function lockIndex() {
    const at = frames.findIndex(f => f.stop);
    if (at>=0) return at;
    return finished && frames.length===strokes.length ? frames.length-1 : -1;
  }
  function renderGuess() {
    const at = view<0 ? strokes.length-1 : view;
    const frame = frames[at], lock = lockIndex();
    const verdict = $('verdict'), decision = $('decision'), explain = $('explain');
    $('seen').textContent = '已观察 ' + (at+1) + ' 笔';
    $('resultTitle').textContent = view>=0 ? '第 ' + (at+1) + ' 笔的猜测' : 'AI 的实时猜测';
    scores.forEach(({li,name,val,fill},i) => {
      const guess = frame?.top[i];
      li.className = guess ? (i===0 ? 'best' : '') : 'blank';
      name.textContent = guess?.label || '';
      name.title = name.textContent;
      val.textContent = guess ? percent(guess.prob) : '—';
      fill.style.width = (guess ? Math.max(0,Math.min(1,guess.prob))*100 : 0) + '%';
    });
    verdict.dataset.status = '';
    if (failed) {
      decision.textContent = '暂时无法预测';
      explain.textContent = '请检查模型加载状态';
    } else if (at<0) {
      decision.textContent = '等待第一笔';
      explain.textContent = 'AI 会判断是否值得再等一笔';
    } else if (!frame) {
      decision.textContent = engine ? '正在识别…' : '等待模型就绪';
      explain.textContent = '你可以继续画，笔画已保留';
    } else if (lock>=0 && lock<=at) {
      verdict.dataset.status = 'locked';
      const prefix = frames[lock].stop ? '已交卷' : '绘制结束';
      decision.textContent = prefix + ' · ' + frames[lock].top[0].label;
      explain.textContent = '第 ' + (lock+1) + ' 笔 · ' + percent(frames[lock].top[0].prob)
        + (at>lock ? ' · 上方是后续猜测，答案已锁定' : frames[lock].stop ? ' · AI 决定在这里停笔' : ' · 使用最后一笔的猜测');
    } else {
      decision.textContent = '继续等待';
      explain.textContent = at+1>=MAX_STROKES ? '达到 40 笔上限，请完成绘制' :
        view>=0 ? '当时的模型还没有交卷' : '再添一笔，看看 AI 会不会改变答案';
    }
  }
  function history(follow=false) {
    const lock = lockIndex();
    const last = strokes.length - 1;
    const selected = view>=0 ? view : last;
    $('emptyHistory').hidden = Boolean(strokes.length);
    $('historyTip').textContent = last<0 ? '抬笔后自动记录' : '点击任意一笔回放';
    const content = document.createDocumentFragment();
    strokes.forEach((_,i) => {
      const f = frames[i];
      const item = make('button','moment');
      item.type = 'button';
      item.dataset.i = i;
      item.dataset.lock = i===lock;
      item.setAttribute('aria-pressed',String(i===selected));
      const thumb = make('canvas','');
      thumb.setAttribute('aria-hidden','true');
      paint(thumb,strokes.slice(0,i+1),true);
      const label = f ? f.top[0].label+' '+percent(f.top[0].prob) : failed ? '暂无预测' : '预测中…';
      let action = !f ? '—' : lock<0 || i<lock ? '继续等待' :
        i===lock ? (f.stop ? 'AI 交卷' : '最终答案') : '交卷后';
      item.title = '第 '+(i+1)+' 笔 · '+label+' · '+action;
      item.append(thumb,make('span','','第 '+(i+1)+' 笔'),make('strong','',label),make('span','',action));
      content.append(item);
    });
    timeline.replaceChildren(content);
    if (follow && view<0) {
      const locked = mode.value && lock>=0 && timeline.children[lock];
      timeline.scrollLeft = locked ? Math.max(0,locked.offsetLeft-timeline.firstChild.offsetLeft-(timeline.clientWidth-locked.offsetWidth)/2) : timeline.scrollWidth;
    }
  }
  function render(follow=false) {
    repaint(); updateButtons(); renderGuess(); history(follow);
  }

  async function run() {
    if (!engine || busy) return;
    busy=true;
    try {
      while (workQueued) {
        workQueued=false;
        if (!strokes.length) break;
        const ticket = revision;
        const input = strokes.map(s => s.map(p => p.slice()));
        const config = {model:model.value,strategy:strategy.value,budget:budget.value};
        state('识别中','busy');
        await new Promise(resolve => requestAnimationFrame(resolve));
        if (ticket !== revision) continue;
        try {
          const out = await engine.predict(input,config);
          if (ticket !== revision) continue;
          if (!Array.isArray(out) || out.length!==input.length || out.some(f=>!f.top?.length)) {
            throw new Error('预测结果与笔数不匹配');
          }
          frames=out;
          failed=false;
          render(true);
        } catch (err) {
          if (ticket !== revision) continue;
          failed=true;
          notice('推理失败，试试撤销这一笔或切换策略。'+(err.message||''));
          console.error(err);
          render();
        }
      }
    } finally {
      busy=false;
      state(failed?'识别失败':'模型就绪',failed?'error':'ready');
    }
  }
  function update(reset=false) {
    revision++;
    if (reset) frames=[];
    else frames=frames.slice(0,strokes.length);
    if (engine) {notice();failed=false;}
    render(true);
    workQueued=Boolean(strokes.length);
    if (workQueued) run();
  }

  function position(e) {
    const {left,top,width,height}=pad.getBoundingClientRect();
    const unit=scaleFor(width,height);
    const coord=(x,extent)=>Math.min(255,Math.max(0,(Math.max(0,Math.min(x,extent))-extent/2)/unit+127.5));
    return [coord(e.clientX-left,width),coord(e.clientY-top,height)];
  }
  function append(e) {
    const point=position(e);
    const prev=drawing[drawing.length-1];
    if (!prev || Math.hypot(point[0]-prev[0],point[1]-prev[1])>.05) drawing.push(point);
  }
  function cancel() {
    const id=pointer;
    drawing=null; pointer=null;
    if (id!==null && pad.hasPointerCapture(id)) pad.releasePointerCapture(id);
    repaint();
  }
  pad.addEventListener('pointerdown',e=>{
    if (e.button!==0 || !e.isPrimary || pointer!==null) return;
    if (finished || view>=0) return;
    if (strokes.length>=MAX_STROKES) return notice('每张最多 40 笔，请完成绘制或清空后再试。');
    // Fit the whole rectangular drawing surface inside a 255 × 255 square.
    // Keep that aspect ratio across resizes, including screen rotation.
    if (!strokes.length) {
      const {width,height}=pad.getBoundingClientRect();
      const unit=Math.max(width,height)/255;
      field=[width/unit,height/unit];
    }
    pointer=e.pointerId;
    pad.setPointerCapture(pointer);
    drawing=[];
    append(e); requestPaint();
  });
  pad.addEventListener('pointermove',e=>{
    if (e.pointerId!==pointer) return;
    const points=e.getCoalescedEvents?.();
    for (const event of points?.length ? points : [e]) append(event);
    requestPaint();
  });
  pad.addEventListener('pointerup',e=>{
    if (e.pointerId!==pointer) return;
    append(e);
    pointer=null;
    for (const point of drawing) {
      for (let i=0;i<2;i++) field[i]=Math.max(field[i],2*Math.abs(point[i]-127.5));
    }
    strokes.push(drawing);
    drawing=null;
    mode.value='';
    update();
  });
  for (const event of ['lostpointercapture','pointercancel']) {
    pad.addEventListener(event,e=>{ if (e.pointerId===pointer) cancel(); });
  }
  pad.addEventListener('contextmenu',e=>e.preventDefault());
  function replace(paths=[],id='') {
    cancel(); view=-1; finished=false;
    field=[255,255];
    strokes=paths.map(s=>s.map(p=>p.slice()));
    mode.value=id;
    update(true);
  }
  function loadExample(i) {
    nextExample=(i+1)%examples.length;
    replace(examples[i].strokes.slice(0,MAX_STROKES),String(i));
  }
  $('example').onclick=()=>loadExample(nextExample);
  $('clear').onclick=()=>replace();
  $('retry').onclick=()=>location.reload();
  $('undo').onclick=()=>{
    cancel(); view=-1; finished=false;
    strokes.pop(); mode.value='';
    update();
  };
  $('finish').onclick=()=>{
    if (finished) return replace();
    cancel(); view=-1; finished=true;
    render(true);
  };
  mode.onchange=()=>mode.value==='' ? replace() : loadExample(Number(mode.value));
  for (const ctrl of [model,strategy,budget]) {
    ctrl.onchange=()=>{setChoices(); update(true);};
  }
  function selectMoment(i) {
    cancel();
    view=i===view || i===strokes.length-1 ? -1 : i;
    render(view<0);
  }
  timeline.addEventListener('click',e=>{
    const button=e.target.closest('.moment');
    if (button) selectMoment(Number(button.dataset.i));
  });
  $('live').onclick=()=>selectMoment(-1);
  window.addEventListener('keydown',e=>{
    if (e.target instanceof HTMLSelectElement || e.altKey) return;
    if ((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z') {
      e.preventDefault(); $('undo').click();
    }
    if (e.key==='Escape') selectMoment(-1);
  });
  new ResizeObserver(requestPaint).observe(pad);

  async function init() {
    render();
    try {
      const api = window.QuickDrawEngine;
      if (!api) throw new Error('没有找到推理脚本');
      const loaded = await api.load(msg=>state(String(msg),'busy'));
      engine=loaded;
      options(model,engine.models,'ga');
      setChoices(true);
      examples=engine.examples || [];
      options(mode,[{id:'',label:'自由绘制'},...examples.map((o,i)=>({id:String(i),label:'示例 · '+o.label}))],'');
      $('example').disabled=!examples.length;
      state('模型就绪');
      update(true);
    } catch (err) {
      failed=true;
      state('模型不可用','error');
      notice('模型加载失败。请确认网页和模型文件完整。'+(err.message||''),true);
      console.error(err);
      renderGuess();
    }
  }
  init();
})();
