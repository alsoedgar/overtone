#ifndef OVT_WEB_UI_ASSETS_JS_EDITOR_H_
#define OVT_WEB_UI_ASSETS_JS_EDITOR_H_

#include <string>

namespace overtone::web_ui {

inline void AppendAssetsJsEditor(std::string& h) {
  h += R"JS(function cloneNotes(arr){
  return (arr||[]).map(n=>({
    string_number:Number(n.string_number)||1,
    fret:Number(n.fret)||0,
    midi_pitch:Number(n.midi_pitch)||60,
    tick:Math.max(0,Math.round(Number(n.tick)||0)),
    duration_ticks:Math.max(1,Math.round(Number(n.duration_ticks)||1)),
    velocity:n.velocity!=null?Number(n.velocity):0.8
  }));
}

function tickToSec(tick){
  const t=Math.max(0,Number(tick)||0);
  const sc=S.score;
  const div=(sc&&sc.divisions>0)?sc.divisions:4;
  const bpm=(sc&&sc.bpm>0)?sc.bpm:(S.bpm||120);
  const beatDur=60/bpm;
  const beats=(sc&&Array.isArray(sc.beats_sec)&&sc.beats_sec.length>=2)?sc.beats_sec:null;
  const beat=t/div;
  if(!beats) return beat*beatDur;
  if(beat<=0) return Math.max(0,beats[0]+beat*beatDur);
  const lastIdx=beats.length-1;
  if(beat>=lastIdx) return Math.max(0,beats[lastIdx]+(beat-lastIdx)*beatDur);
  const idx=Math.floor(beat);
  const frac=beat-idx;
  return Math.max(0,beats[idx]+frac*(beats[idx+1]-beats[idx]));
}

function secToTick(sec){
  const s=Math.max(0,Number(sec)||0);
  const sc=S.score;
  const div=(sc&&sc.divisions>0)?sc.divisions:4;
  const bpm=(sc&&sc.bpm>0)?sc.bpm:(S.bpm||120);
  const beatDur=60/bpm;
  const beats=(sc&&Array.isArray(sc.beats_sec)&&sc.beats_sec.length>=2)?sc.beats_sec:null;
  if(!beats) return Math.max(0,Math.round(s*(div/beatDur)));
  let beat=0;
  if(s<=beats[0]) beat=(s-beats[0])/beatDur;
  else if(s>=beats[beats.length-1]) beat=(beats.length-1)+(s-beats[beats.length-1])/beatDur;
  else{
    let lo=0, hi=beats.length-1;
    while(lo+1<hi){
      const mid=(lo+hi)>>1;
      if(beats[mid]<=s) lo=mid; else hi=mid;
    }
    const seg=beats[lo+1]-beats[lo];
    beat=seg>1e-9?(lo+(s-beats[lo])/seg):lo;
  }
  return Math.max(0,Math.round(beat*div));
}

function normalizeScore(raw){
  const opens=(Array.isArray(raw.open_midi)&&raw.open_midi.length)?raw.open_midi.slice():[64,59,55,50,45,40];
  const div=Math.max(1,Number(raw.divisions)||4);
  const rawBpm=raw.tempo_bpm>0?raw.tempo_bpm:(raw.bpm>0?raw.bpm:0);
  const bpm=rawBpm>0?Number(rawBpm):(S.bpm||120);
  const bMeas=Math.max(1,Number(raw.beats_per_measure)||4);
  const tab=cloneNotes(raw.tab_notes);
  const qNotes=Array.isArray(raw.quantized_notes)&&raw.quantized_notes.length?raw.quantized_notes:null;
  const srcNotes=qNotes||(Array.isArray(raw.notes)&&raw.notes.length?raw.notes:null);
  const notes=srcNotes
    ? srcNotes.map(n=>({
        midi_pitch:Number(n.midi_pitch)||60,
        start_tick:Math.max(0,Math.round(Number(n.start_tick!=null?n.start_tick:n.tick)||0)),
        duration_ticks:Math.max(1,Math.round(Number(n.duration_ticks)||1)),
        velocity:n.velocity!=null?Number(n.velocity):0.8,
        confidence:n.confidence!=null?Number(n.confidence):1.0
      }))
    : tab.map(t=>({midi_pitch:t.midi_pitch,start_tick:t.tick,duration_ticks:t.duration_ticks,velocity:t.velocity,confidence:1.0}));
  let maxT=Math.max(Number(raw.total_ticks)||0,div*bMeas*4);
  for(const t of tab) maxT=Math.max(maxT,t.tick+t.duration_ticks+div);
  return{
    title:raw.title||'',
    bpm:bpm,
    divisions:div,
    beats_per_measure:bMeas,
    beat_type:Math.max(1,Number(raw.beat_type)||4),
    total_ticks:maxT,
    duration_sec:Number(raw.duration_sec)||S.durationSec||0,
    tuning_name:raw.tuning_name||'',
    open_midi:opens,
    max_fret:Math.max(12,Number(raw.max_fret)||24),
    beats_sec:Array.isArray(raw.beats_sec)?raw.beats_sec.slice():[],
    key:raw.key||null,
    chords:Array.isArray(raw.chords)?raw.chords.slice():[],
    notes:notes,
    tab_notes:tab
  };
}

function setScoreData(raw,source,resetHistory){
  S.score=normalizeScore(raw);
  S.scoreSource=source;
  if(S.score.title){
    const sub=S.score.tuning_name?' ('+S.score.tuning_name+')':'';
    $('scoreTitle').textContent=S.score.title+sub;
  }
  if(S.score.bpm>0&&!S.status) S.bpm=S.score.bpm;
  if(resetHistory){
    S.undoStack=[];
    S.redoStack=[];
    setDirty(false);
    S.selIdx=-1;
  }
  if(S.selIdx>=S.score.tab_notes.length) S.selIdx=S.score.tab_notes.length-1;
  updateUndoButtons();
  updateEditorSelectionUI();
  renderScore();
}

function loadScoreFromSnapshot(s){
  if(!s||!s.notation) return;
  const n=s.notation;
  setScoreData({
    title:s.track_title||'Score & Tablature',
    bpm:s.tempo_bpm||S.bpm,
    divisions:n.divisions,
    beats_per_measure:n.beats_per_measure,
    beat_type:n.beat_type,
    total_ticks:n.total_ticks,
    duration_sec:s.total_duration_sec,
    tuning_name:n.tuning_name,
    open_midi:n.open_midi,
    notes:n.notes,
    tab_notes:n.tab_notes,
    key:s.key,
    chords:(s.chord&&s.chord.symbol&&s.chord.symbol!=='N/C')?[s.chord]:[]
  },'snapshot',true);
}

async function fetchScore(){
  try{
    const res=await apiFetch('/api/score');
    if(res.ok&&res.data&&Array.isArray(res.data.tab_notes)){
      setScoreData(res.data,'api',true);
      return true;
    }
  }catch(e){
    setNotice('Could not load score: '+e.message,'warn');
  }
  if(S.lastSnap&&S.lastSnap.notation) loadScoreFromSnapshot(S.lastSnap);
  return false;
}

function setDirty(dirty,flashOk){
  S.dirty=!!dirty;
  const badge=$('saveBadge');
  if(S.dirty){
    badge.textContent='Unsaved';
    badge.className='save-badge dirty';
  }else if(flashOk){
    badge.textContent='Saved';
    badge.className='save-badge ok';
  }else{
    badge.className='save-badge hidden';
  }
}

function pushUndo(){
  if(!S.score) return;
  S.undoStack.push(cloneNotes(S.score.tab_notes));
  if(S.undoStack.length>MAX_UNDO) S.undoStack.shift();
  S.redoStack=[];
  updateUndoButtons();
}

function updateUndoButtons(){
  $('edUndo').disabled=S.undoStack.length===0;
  $('edRedo').disabled=S.redoStack.length===0;
}

function syncNotesFromTab(){
  if(!S.score) return;
  S.score.notes=S.score.tab_notes.map(t=>({
    midi_pitch:t.midi_pitch,
    start_tick:t.tick,
    duration_ticks:t.duration_ticks,
    velocity:t.velocity
  }));
  let maxT=Math.max(S.score.total_ticks,S.score.divisions*S.score.beats_per_measure*4);
  for(const t of S.score.tab_notes) maxT=Math.max(maxT,t.tick+t.duration_ticks+S.score.divisions);
  S.score.total_ticks=maxT;
}

function updateEditorSelectionUI(){
  const info=$('selInfo');
  const fretIn=$('edFret');
  const has=!!(S.score&&S.selIdx>=0&&S.selIdx<S.score.tab_notes.length);
  ['edOctDown','edSemiDown','edSemiUp','edOctUp','edStrUp','edStrDown','edStartMinus','edStartPlus','edDurMinus','edDurPlus','edDel'].forEach(id=>{
    const el=$(id); if(el) el.disabled=!has;
  });
  if(!has){
    info.textContent='No note selected';
    fretIn.value='0';
    fretIn.disabled=true;
    return;
  }
  const tn=S.score.tab_notes[S.selIdx];
  const tSec=tickToSec(tn.tick).toFixed(2);
  info.textContent='S'+tn.string_number+' F'+tn.fret+' \u00B7 '+midiName(tn.midi_pitch)+' ('+tn.midi_pitch+') @ '+tSec+'s';
  fretIn.disabled=false;
  fretIn.max=String(S.score.max_fret||24);
  fretIn.value=String(tn.fret);
}

function afterEdit(preview){
  syncNotesFromTab();
  setDirty(true);
  updateEditorSelectionUI();
  renderScore();
  if(preview&&S.score&&S.selIdx>=0&&S.selIdx<S.score.tab_notes.length){
    const tn=S.score.tab_notes[S.selIdx];
    const dur=Math.max(0.25,tickToSec(tn.tick+tn.duration_ticks)-tickToSec(tn.tick));
    previewNote(tn.midi_pitch,dur,tn.velocity);
  }
}

function undoEdit(){
  if(!S.score||!S.undoStack.length) return;
  S.redoStack.push(cloneNotes(S.score.tab_notes));
  S.score.tab_notes=S.undoStack.pop();
  if(S.selIdx>=S.score.tab_notes.length) S.selIdx=S.score.tab_notes.length-1;
  syncNotesFromTab();
  setDirty(true);
  updateUndoButtons();
  updateEditorSelectionUI();
  renderScore();
}

function redoEdit(){
  if(!S.score||!S.redoStack.length) return;
  S.undoStack.push(cloneNotes(S.score.tab_notes));
  S.score.tab_notes=S.redoStack.pop();
  if(S.selIdx>=S.score.tab_notes.length) S.selIdx=S.score.tab_notes.length-1;
  syncNotesFromTab();
  setDirty(true);
  updateUndoButtons();
  updateEditorSelectionUI();
  renderScore();
}
)JS";

  h += R"JS(function selectedNote(){
  if(!S.score||S.selIdx<0||S.selIdx>=S.score.tab_notes.length) return null;
  return S.score.tab_notes[S.selIdx];
}

function nudgePitch(delta){
  const tn=selectedNote(); if(!tn) return;
  const opens=S.score.open_midi, maxF=S.score.max_fret||24;
  const open=opens[tn.string_number-1];
  const nextMidi=clamp(tn.midi_pitch+delta,Math.min(...opens),Math.max(...opens)+maxF);
  pushUndo();
  let newFret=nextMidi-open;
  if(newFret>=0&&newFret<=maxF){
    tn.fret=newFret;
    tn.midi_pitch=nextMidi;
  }else{
    let bestS=-1, bestF=999;
    for(let i=0;i<opens.length;i++){
      const f=nextMidi-opens[i];
      if(f>=0&&f<=maxF&&f<bestF){bestF=f;bestS=i+1;}
    }
    if(bestS>0){tn.string_number=bestS;tn.fret=bestF;tn.midi_pitch=nextMidi;}
    else{tn.fret=clamp(newFret,0,maxF);tn.midi_pitch=open+tn.fret;}
  }
  afterEdit(true);
}

function shiftString(dir){
  const tn=selectedNote(); if(!tn) return;
  const opens=S.score.open_midi, maxF=S.score.max_fret||24;
  const nextS=tn.string_number+dir;
  if(nextS<1||nextS>opens.length) return;
  const nextFret=tn.midi_pitch-opens[nextS-1];
  if(nextFret<0||nextFret>maxF){
    setNotice('Cannot move '+midiName(tn.midi_pitch)+' to string '+nextS+' (fret '+nextFret+' out of 0..'+maxF+').','warn');
    return;
  }
  pushUndo();
  tn.string_number=nextS;
  tn.fret=nextFret;
  afterEdit(true);
}

function setSelectedFret(rawVal){
  const tn=selectedNote(); if(!tn) return;
  const maxF=S.score.max_fret||24;
  const f=clamp(Math.round(Number(rawVal)||0),0,maxF);
  const open=S.score.open_midi[tn.string_number-1];
  if(f===tn.fret) return;
  pushUndo();
  tn.fret=f;
  tn.midi_pitch=open+f;
  afterEdit(true);
}

function nudgeStart(delta){
  const tn=selectedNote(); if(!tn) return;
  const next=Math.max(0,tn.tick+delta);
  if(next===tn.tick) return;
  pushUndo();
  tn.tick=next;
  afterEdit(false);
  seekTo(tickToSec(tn.tick));
}

function nudgeDur(delta){
  const tn=selectedNote(); if(!tn) return;
  const next=Math.max(1,tn.duration_ticks+delta);
  if(next===tn.duration_ticks) return;
  pushUndo();
  tn.duration_ticks=next;
  afterEdit(false);
}

function addNoteAtPlayhead(){
  if(!S.score) return;
  pushUndo();
  const ref=selectedNote();
  const sNum=ref?ref.string_number:Math.min(3,S.score.open_midi.length);
  const fret=ref?ref.fret:0;
  const open=S.score.open_midi[sNum-1];
  const tick=secToTick(getPlayheadSec());
  const dupIdx=S.score.tab_notes.findIndex(n=>n.tick===tick&&n.string_number===sNum);
  if(dupIdx>=0){
    S.selIdx=dupIdx;
    updateEditorSelectionUI();
    renderScore();
    setNotice('Note already exists on string '+sNum+' at that tick; selected existing note.','warn');
    return;
  }
  S.score.tab_notes.push({
    string_number:sNum,
    fret:fret,
    midi_pitch:open+fret,
    tick:tick,
    duration_ticks:Math.max(1,S.score.divisions),
    velocity:0.8
  });
  S.selIdx=S.score.tab_notes.length-1;
  afterEdit(true);
  scrollNoteIntoView(tick);
}

function deleteSelected(){
  if(!selectedNote()) return;
  pushUndo();
  S.score.tab_notes.splice(S.selIdx,1);
  if(S.selIdx>=S.score.tab_notes.length) S.selIdx=S.score.tab_notes.length-1;
  afterEdit(false);
}

function selectRelative(dir){
  if(!S.score||!S.score.tab_notes.length) return;
  const order=S.score.tab_notes.map((n,i)=>({i,t:n.tick,s:n.string_number}))
    .sort((a,b)=>(a.t-b.t)||(a.s-b.s));
  let pos=order.findIndex(x=>x.i===S.selIdx);
  if(pos<0) pos=dir>0?-1:order.length;
  pos=clamp(pos+dir,0,order.length-1);
  S.selIdx=order[pos].i;
  updateEditorSelectionUI();
  renderScore();
  const tn=S.score.tab_notes[S.selIdx];
  seekTo(tickToSec(tn.tick));
  scrollNoteIntoView(tn.tick);
  previewNote(tn.midi_pitch,Math.max(0.25,tickToSec(tn.tick+tn.duration_ticks)-tickToSec(tn.tick)),tn.velocity);
}

async function saveNotes(resolveTab){
  if(!S.score) return;
  const btn=resolveTab?$('edAutoFret'):$('edApplySave');
  btn.disabled=true;
  try{
    const res=await apiFetch('/api/notes',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        resolve_tab:!!resolveTab,
        tab_notes:cloneNotes(S.score.tab_notes)
      })
    });
    if(res.ok&&res.data&&Array.isArray(res.data.tab_notes)){
      S.snapCache.clear();
      setScoreData(res.data,'api',false);
      setDirty(false,true);
      setNotice(resolveTab?'Auto-fret voicing updated and saved.':'Notes applied and saved.','ok');
    }else{
      setNotice((res.data&&(res.data.error||res.data.message))||('Save failed (HTTP '+res.status+').'),'err');
    }
  }catch(e){
    setNotice('Save error: '+e.message,'err');
  }finally{
    btn.disabled=false;
  }
}
)JS";

  h += R"JS(function computeLayout(){
  const sc=S.score;
  const div=sc?sc.divisions:4, bMeas=sc?sc.beats_per_measure:4;
  const opens=(sc&&sc.open_midi.length)?sc.open_midi:[64,59,55,50,45,40];
  const pxPerTick=Math.max(10,Math.min(26,Math.round(92/div)));
  const totalTicks=sc?Math.max(sc.total_ticks,div*bMeas*4):div*bMeas*4;
  const x0=84;
  const width=Math.max(1120,x0+totalTicks*pxPerTick+48);
  S.layout={
    x0,pxPerTick,width,totalTicks,divisions:div,bpm:sc?sc.bpm:120,
    beatsPerMeasure:bMeas,openMidi:opens,maxFret:sc?sc.max_fret:24,
    topSheet:46,stepSheet:11,topTab:28,stepTab:18
  };
  return S.layout;
}

function tickToX(tick){return S.layout.x0+tick*S.layout.pxPerTick;}
function xToTick(x){return Math.max(0,(x-S.layout.x0)/Math.max(1,S.layout.pxPerTick));}

function svgClickSeek(svg,ev){
  if(ev.target&&ev.target.closest&&ev.target.closest('[data-idx]')) return;
  const rect=svg.getBoundingClientRect();
  const scale=svg.viewBox.baseVal.width/Math.max(1,rect.width);
  const x=(ev.clientX-rect.left)*scale;
  const t=xToTick(x);
  seekTo(tickToSec(t));
}

function renderScoreLoopOverlay(){
  const ids=['loopSheet','loopTab'];
  for(const id of ids){
    const el=$(id);
    if(!el) continue;
    if(S.loopA!==null&&S.loopB!==null&&S.loopB>S.loopA){
      const x1=tickToX(secToTick(S.loopA));
      const x2=tickToX(secToTick(S.loopB));
      el.setAttribute('x',String(x1));
      el.setAttribute('width',String(Math.max(3,x2-x1)));
      el.classList.remove('hidden');
    }else{
      el.classList.add('hidden');
    }
  }
}

function scrollNoteIntoView(tick){
  const wrap=$('scoreBody');
  if(!wrap) return;
  const x=tickToX(tick);
  const vl=wrap.scrollLeft, vr=vl+wrap.clientWidth;
  if(x<vl+70||x>vr-90){
    wrap.scrollLeft=Math.max(0,x-wrap.clientWidth*0.28);
  }
}

function updateScorePlayhead(tSec,forceScroll){
  if(S.scoreView==='hidden'||!S.score) return;
  const curTick=secToTick(tSec);
  const phX=tickToX(curTick);
  const phS=$('phSheet'), phT=$('phTab');
  if(phS){phS.setAttribute('x1',String(phX));phS.setAttribute('x2',String(phX));}
  if(phT){phT.setAttribute('x1',String(phX));phT.setAttribute('x2',String(phX));}
  const active=new Set();
  const tab=S.score.tab_notes;
  for(let i=0;i<tab.length;i++){
    const tn=tab[i];
    if(curTick>=tn.tick&&curTick<tn.tick+Math.max(1,tn.duration_ticks)) active.add(i);
  }
  for(const i of S.lastNowSet){
    if(!active.has(i)){
      const sNode=$('sn-'+i), tNode=$('tn-'+i);
      if(sNode) sNode.classList.remove('is-now');
      if(tNode) tNode.classList.remove('is-now');
    }
  }
  for(const i of active){
    if(!S.lastNowSet.has(i)){
      const sNode=$('sn-'+i), tNode=$('tn-'+i);
      if(sNode) sNode.classList.add('is-now');
      if(tNode) tNode.classList.add('is-now');
    }
  }
  S.lastNowSet=active;
  const playing=(S.audioMode==='audio'&&!audioEl.paused)||S.editedPlaying||(S.audioMode==='sse'&&S.playing);
  if(forceScroll||playing){
    const wrap=$('scoreBody');
    const vl=wrap.scrollLeft, vr=vl+wrap.clientWidth;
    if(phX>vr-120||phX<vl+40){
      wrap.scrollLeft=Math.max(0,phX-wrap.clientWidth*0.2);
    }
  }
}

function selectNote(idx){
  if(!S.score||idx<0||idx>=S.score.tab_notes.length) return;
  S.selIdx=idx;
  updateEditorSelectionUI();
  renderScore();
  const tn=S.score.tab_notes[idx];
  const sec=tickToSec(tn.tick);
  seekTo(sec);
  previewNote(tn.midi_pitch,Math.max(0.25,tickToSec(tn.tick+tn.duration_ticks)-sec),tn.velocity);
}
)JS";

  h += R"JS(function renderScore(){
  if(S.scoreView==='hidden'||!S.score) return;
  const sc=S.score;
  const L=computeLayout();
  const measTicks=L.divisions*L.beatsPerMeasure;
  const curSec=getPlayheadSec();
  const curTick=secToTick(curSec);
  const phX=tickToX(curTick);
  S.lastNowSet=new Set();

  if(S.scoreView==='both'||S.scoreView==='sheet'){
    const svg=$('svgSheet');
    clear(svg);
    const top=L.topSheet, step=L.stepSheet, h=188;
    svg.setAttribute('width',String(L.width));
    svg.setAttribute('height',String(h));
    svg.setAttribute('viewBox','0 0 '+L.width+' '+h);

    const loopRect=svgEl('rect',{id:'loopSheet',x:0,y:top-16,width:0,height:4*step+32,fill:'rgba(179,116,20,0.16)',class:'hidden'});
    svg.appendChild(loopRect);

    for(let i=0;i<5;i++){
      svg.appendChild(svgEl('line',{x1:L.x0-58,x2:L.width-16,y1:top+i*step,y2:top+i*step,stroke:'#8d816a','stroke-width':1}));
    }
    const isBass=(L.openMidi[0]||64)<52;
    const isGuitar8vb=!isBass&&(L.openMidi.length>=6||(L.openMidi[L.openMidi.length-1]||60)<50);
    const basePos=isBass?18:30;
    const fifths=(sc.key&&Number.isFinite(Number(sc.key.fifths)))?Number(sc.key.fifths):0;
    const useFlats=fifths<0;
    svg.appendChild(svgEl('text',{x:L.x0-54,y:top+(isBass?30:33),'font-family':'Georgia,serif','font-size':isBass?32:40,fill:'#24201a'},isBass?'F':'G'));
    if(isGuitar8vb){
      svg.appendChild(svgEl('text',{x:L.x0-47,y:top+51,'font-family':'Georgia,serif','font-size':9,fill:'#24201a'},'8'));
    }
    const sharpYs=[0,1.5,-0.5,1,2.5,0.5,2];
    const flatYs=[2,0.5,2.5,1,3,1.5,3.5];
    const sigCount=Math.min(7,Math.abs(Math.round(fifths)));
    for(let k=0;k<sigCount;k++){
      const sy=top+(useFlats?flatYs[k]:sharpYs[k])*step;
      svg.appendChild(svgEl('text',{x:L.x0-36+k*6,y:sy+4,'font-family':'Georgia,serif','font-size':11,fill:'#24201a'},useFlats?'\u266D':'\u266F'));
    }
    svg.appendChild(svgEl('text',{x:L.x0-16,y:top+19,'font-family':'Georgia,serif','font-size':13,'font-weight':'bold',fill:'#24201a'},L.beatsPerMeasure));
    svg.appendChild(svgEl('text',{x:L.x0-16,y:top+37,'font-family':'Georgia,serif','font-size':13,'font-weight':'bold',fill:'#24201a'},sc.beat_type));

    let mNum=1;
    for(let t=0;t<=L.totalTicks;t+=measTicks){
      const bx=tickToX(t);
      svg.appendChild(svgEl('line',{x1:bx,x2:bx,y1:top,y2:top+4*step,stroke:'#6f634f','stroke-width':1.1}));
      svg.appendChild(svgEl('text',{x:bx+4,y:top-6,'font-family':'ui-monospace,monospace','font-size':9.5,fill:'#7b705d'},mNum++));
    }
    for(const ch of sc.chords){
      const cSec=ch.start_sec!=null?Number(ch.start_sec):(ch.time_sec!=null?Number(ch.time_sec):null);
      const cTick=ch.tick!=null?Number(ch.tick):(cSec!=null?secToTick(cSec):null);
      if(cTick!==null&&ch.symbol&&ch.symbol!=='N/C'){
        svg.appendChild(svgEl('text',{x:tickToX(cTick),y:top-20,'font-family':'Georgia,serif','font-size':11.5,'font-weight':'bold',fill:'#6a4e26'},ch.symbol));
      }
    }

    for(let i=0;i<sc.tab_notes.length;i++){
      const tn=sc.tab_notes[i];
      const nx=tickToX(tn.tick);
      const writtenMidi=isGuitar8vb?(tn.midi_pitch+12):tn.midi_pitch;
      const oct=Math.floor(writtenMidi/12)-1, pc=((writtenMidi%12)+12)%12;
      const diatFlat=[0,1,1,2,2,3,4,4,5,5,6,6];
      const pos=oct*7+(useFlats?diatFlat[pc]:DIATONIC[pc]);
      const ny=top+4*step-(pos-basePos)*(step/2);
      const filled=tn.duration_ticks<L.divisions*2;
      const cls='sc-note'+(i===S.selIdx?' is-sel':'');
      const g=svgEl('g',{id:'sn-'+i,class:cls,'data-idx':String(i)});
      for(let ly=top+5*step;ly<=ny+1;ly+=step){
        g.appendChild(svgEl('line',{x1:nx-8,x2:nx+8,y1:ly,y2:ly,stroke:'#6f634f','stroke-width':1}));
      }
      for(let ly=top-step;ly>=ny-1;ly-=step){
        g.appendChild(svgEl('line',{x1:nx-8,x2:nx+8,y1:ly,y2:ly,stroke:'#6f634f','stroke-width':1}));
      }
      if(IS_SHARP[pc]){
        g.appendChild(svgEl('text',{x:nx-12,y:ny+4,'font-family':'Georgia,serif','font-size':11.5,fill:'#24201a'},useFlats?'\u266D':'\u266F'));
      }
      g.appendChild(svgEl('ellipse',{cx:nx,cy:ny,rx:5.2,ry:3.8,fill:filled?'#24201a':'#f7f2e7',stroke:'#24201a','stroke-width':1.4,transform:'rotate(-18 '+nx+' '+ny+')'}));
      const stemUp=pos<basePos+4;
      g.appendChild(svgEl('line',{x1:stemUp?nx+4.7:nx-4.7,x2:stemUp?nx+4.7:nx-4.7,y1:ny,y2:stemUp?ny-25:ny+25,stroke:'#24201a','stroke-width':1.15}));
      g.appendChild(svgEl('circle',{cx:nx,cy:ny,r:10,fill:'transparent'}));
      g.addEventListener('click',ev=>{ev.stopPropagation();selectNote(i);});
      svg.appendChild(g);
    }
    svg.appendChild(svgEl('line',{id:'phSheet',x1:phX,x2:phX,y1:top-16,y2:top+4*step+18,stroke:'#b37414','stroke-width':2}));
  }

  if(S.scoreView==='both'||S.scoreView==='tab'){
    const svg=$('svgTab');
    clear(svg);
    const opens=L.openMidi, nStr=opens.length, top=L.topTab, step=L.stepTab;
    const bot=top+(nStr-1)*step, h=bot+26;
    svg.setAttribute('width',String(L.width));
    svg.setAttribute('height',String(h));
    svg.setAttribute('viewBox','0 0 '+L.width+' '+h);

    const loopRect=svgEl('rect',{id:'loopTab',x:0,y:top-10,width:0,height:(bot-top)+20,fill:'rgba(179,116,20,0.16)',class:'hidden'});
    svg.appendChild(loopRect);

    for(let i=0;i<nStr;i++){
      const y=top+i*step;
      svg.appendChild(svgEl('text',{x:22,y:y+4,'font-family':'ui-monospace,monospace','font-size':11,fill:'#5e5443'},midiName(opens[i])));
      svg.appendChild(svgEl('line',{x1:L.x0-12,x2:L.width-16,y1:y,y2:y,stroke:'#8d816a','stroke-width':1+(i*0.18)}));
    }
    for(let t=0;t<=L.totalTicks;t+=measTicks){
      const bx=tickToX(t);
      svg.appendChild(svgEl('line',{x1:bx,x2:bx,y1:top,y2:bot,stroke:'#6f634f','stroke-width':1.1}));
    }
    for(let i=0;i<sc.tab_notes.length;i++){
      const tn=sc.tab_notes[i];
      const sIdx=tn.string_number-1;
      if(sIdx<0||sIdx>=nStr) continue;
      const x=tickToX(tn.tick), y=top+sIdx*step;
      const cls='sc-tab'+(i===S.selIdx?' is-sel':'');
      const g=svgEl('g',{id:'tn-'+i,class:cls,'data-idx':String(i)});
      const txt=String(tn.fret);
      const rw=txt.length>1?19:15;
      g.appendChild(svgEl('rect',{x:x-rw/2,y:y-7.5,width:rw,height:15,rx:2,fill:'#f7f2e7',stroke:'transparent','stroke-width':1}));
      g.appendChild(svgEl('text',{x:x,y:y+4,'text-anchor':'middle','font-family':'ui-monospace,monospace','font-size':11.5,'font-weight':'bold',fill:'#24201a'},txt));
      g.addEventListener('click',ev=>{ev.stopPropagation();selectNote(i);});
      svg.appendChild(g);
    }
    svg.appendChild(svgEl('line',{id:'phTab',x1:phX,x2:phX,y1:top-12,y2:bot+12,stroke:'#b37414','stroke-width':2}));
  }
  renderScoreLoopOverlay();
  updateScorePlayhead(curSec,false);
}

function bindEditorEvents(){
  document.querySelectorAll('[data-view]').forEach(btn=>{
    btn.onclick=()=>{
      S.scoreView=btn.dataset.view;
      document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b===btn));
      $('scoreBody').classList.toggle('hidden',S.scoreView==='hidden');
      $('svgSheet').classList.toggle('hidden',S.scoreView==='tab'||S.scoreView==='hidden');
      $('svgTab').classList.toggle('hidden',S.scoreView==='sheet'||S.scoreView==='hidden');
      renderScore();
    };
  });
  $('svgSheet').addEventListener('click',ev=>svgClickSeek($('svgSheet'),ev));
  $('svgTab').addEventListener('click',ev=>svgClickSeek($('svgTab'),ev));
  $('edOctDown').onclick=()=>nudgePitch(-12);
  $('edSemiDown').onclick=()=>nudgePitch(-1);
  $('edSemiUp').onclick=()=>nudgePitch(1);
  $('edOctUp').onclick=()=>nudgePitch(12);
  $('edStrUp').onclick=()=>shiftString(-1);
  $('edStrDown').onclick=()=>shiftString(1);
  $('edFret').onchange=e=>setSelectedFret(e.target.value);
  $('edStartMinus').onclick=()=>nudgeStart(-1);
  $('edStartPlus').onclick=()=>nudgeStart(1);
  $('edDurMinus').onclick=()=>nudgeDur(-1);
  $('edDurPlus').onclick=()=>nudgeDur(1);
  $('edAdd').onclick=addNoteAtPlayhead;
  $('edDel').onclick=deleteSelected;
  $('edUndo').onclick=undoEdit;
  $('edRedo').onclick=redoEdit;
  $('edAutoFret').onclick=()=>saveNotes(true);
  $('edApplySave').onclick=()=>saveNotes(false);
  $('edPreview').onclick=()=>{
    S.previewTone=!S.previewTone;
    $('edPreview').classList.toggle('active',S.previewTone);
  };
  $('edPlayEdited').onclick=togglePlayEdited;
  window.addEventListener('beforeunload',ev=>{
    if(S.dirty){ev.preventDefault();ev.returnValue='';}
  });
}
)JS";
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_JS_EDITOR_H_
