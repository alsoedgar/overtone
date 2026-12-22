#ifndef OVT_WEB_UI_ASSETS_JS_CORE_H_
#define OVT_WEB_UI_ASSETS_JS_CORE_H_

#include <string>

namespace overtone::web_ui {

inline void AppendAssetsJsCore(std::string& h) {
  h += R"JS(const STEM_COLORS={vocals:'#e5a93c',bass:'#c27b48',drums:'#c94d3b',other:'#63aa71'};
const STEM_LIST=['vocals','bass','drums','other'];
const NOTE_NAMES=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
const DIATONIC=[0,0,1,1,2,3,3,4,4,5,5,6];
const IS_SHARP=[0,1,0,1,0,0,1,0,1,0,1,0];
const MAX_UPLOAD_BYTES=64*1024*1024;
const MAX_REC_SEC=120;
const MAX_UNDO=100;
const MAX_SNAP_CACHE=600;

const S={
  sessionRev:-1,
  durationSec:0,
  sampleRate:44100,
  bpm:120,
  stem:'mix',
  stemsAvail:null,
  scoreView:'both',
  audioMode:'audio',
  playing:false,
  dragging:false,
  sse:null,
  sseCursorSec:0,
  lastSnap:null,
  snapCache:new Map(),
  snapInFlight:false,
  lastSnapFetchMs:0,
  loopA:null,
  loopB:null,
  loopOn:false,
  liveMode:'none',
  recActive:false,
  previewTone:true,
  editedPlaying:false,
  score:null,
  scoreSource:'none',
  dirty:false,
  selIdx:-1,
  undoStack:[],
  redoStack:[],
  layout:{x0:64,pxPerTick:18,totalTicks:32,divisions:4,bpm:120,beatsPerMeasure:4,openMidi:[64,59,55,50,45,40],maxFret:24,topSheet:46,stepSheet:11,topTab:28,stepTab:18},
  lastNowSet:new Set(),
  scrollFollowTimer:0,
  status:null
};

const $=id=>document.getElementById(id);

function clear(node){
  if(!node) return;
  while(node.firstChild) node.removeChild(node.firstChild);
}

function mk(tag,attrs,...children){
  const el=document.createElement(tag);
  if(attrs){
    for(const k of Object.keys(attrs)){
      const v=attrs[k];
      if(v===null||v===undefined||v===false) continue;
      if(k==='className') el.className=String(v);
      else if(k==='style'&&typeof v==='object') Object.assign(el.style,v);
      else if(k==='dataset'&&typeof v==='object'){
        for(const dk of Object.keys(v)) el.dataset[dk]=String(v[dk]);
      }else if(k.startsWith('on')&&typeof v==='function'){
        el.addEventListener(k.slice(2).toLowerCase(),v);
      }else if(k==='href'){
        const safe=safeHref(String(v));
        if(safe) el.setAttribute('href',safe);
      }else if(v===true){
        el.setAttribute(k,'');
      }else{
        el.setAttribute(k,String(v));
      }
    }
  }
  for(const ch of children){
    if(ch===null||ch===undefined||ch===false) continue;
    if(Array.isArray(ch)){
      for(const sub of ch){
        if(sub!==null&&sub!==undefined&&sub!==false){
          el.appendChild(typeof sub==='object'&&sub.nodeType?sub:document.createTextNode(String(sub)));
        }
      }
    }else{
      el.appendChild(typeof ch==='object'&&ch.nodeType?ch:document.createTextNode(String(ch)));
    }
  }
  return el;
}

function svgEl(tag,attrs,text){
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  if(attrs){
    for(const k of Object.keys(attrs)){
      const v=attrs[k];
      if(v!==null&&v!==undefined) el.setAttribute(k,String(v));
    }
  }
  if(text!==undefined&&text!==null) el.textContent=String(text);
  return el;
}

function safeHref(raw){
  if(typeof raw!=='string') return null;
  const u=raw.trim();
  if(!u) return null;
  if(/^\/api\/[^\s\\]*$/.test(u)) return u;
  if(/^https?:\/\//i.test(u)){
    try{
      const p=new URL(u);
      if(p.protocol==='https:'||p.protocol==='http:') return p.href;
    }catch(_){}
  }
  return null;
}

function fmtTime(sec){
  const t=Math.max(0,Math.round((Number(sec)||0)*10));
  const m=Math.floor(t/600), s=Math.floor(t/10)%60, d=t%10;
  return String(m).padStart(2,'0')+':'+String(s).padStart(2,'0')+'.'+d;
}

function midiName(m){
  const n=Math.round(Number(m)||0);
  return NOTE_NAMES[((n%12)+12)%12]+(Math.floor(n/12)-1);
}

function clamp(v,lo,hi){return Math.max(lo,Math.min(hi,v));}

function setNotice(text,tone,links,actions){
  const box=$('inputNotice');
  box.className='notice '+(tone||'info');
  $('noticeText').textContent=text||'';
  const lk=$('noticeLinks');
  clear(lk);
  if(Array.isArray(links)){
    for(const item of links){
      const href=safeHref(item&&item.url);
      if(!href) continue;
      lk.appendChild(mk('a',{
        className:'btn',href:href,target:'_blank',rel:'noopener noreferrer'
      },item.label||'Open Link'));
    }
  }
  if(Array.isArray(actions)){
    for(const act of actions){
      if(!act||typeof act.onClick!=='function') continue;
      lk.appendChild(mk('button',{type:'button',onClick:act.onClick},act.label||'Action'));
    }
  }
  box.classList.remove('hidden');
}

function hideNotice(){
  $('inputNotice').classList.add('hidden');
}

async function apiFetch(url,opts){
  const o=Object.assign({},opts||{});
  const hdr=Object.assign({},o.headers||{});
  if(o.method&&o.method.toUpperCase()!=='GET'){
    hdr['X-Overtone-Request']='1';
  }
  o.headers=hdr;
  const resp=await fetch(url,o);
  const ct=resp.headers.get('content-type')||'';
  let data=null;
  if(ct.includes('json')){
    try{data=await resp.json();}catch(_){}
  }else{
    const txt=await resp.text();
    try{data=JSON.parse(txt);}catch(_){data={message:txt};}
  }
  return{ok:resp.ok,status:resp.status,data};
}
)JS";

  h += R"JS(const wfCanvas=$('waterfall'), wfCtx=wfCanvas.getContext('2d');
const oscCanvas=$('waveform'), oscCtx=oscCanvas.getContext('2d');
wfCtx.fillStyle='#141615';
wfCtx.fillRect(0,0,wfCanvas.width,wfCanvas.height);

function buildStemCards(){
  const grid=$('stemsGrid');
  clear(grid);
  for(const name of STEM_LIST){
    const card=mk('div',{
      className:'stem',
      id:'stCard-'+name,
      title:'Click to audition '+name+' stem',
      onClick:()=>switchStem(name)
    },
      mk('div',{className:'stem-hd mono'},
        mk('span',null,name.toUpperCase()),
        mk('span',{id:'stPct-'+name},'0%')
      ),
      mk('div',{className:'meter'},
        mk('div',{id:'stBar-'+name,style:{width:'0%',background:STEM_COLORS[name]||'#e5a93c'}})
      ),
      mk('canvas',{id:'stSpec-'+name,width:220,height:28})
    );
    grid.appendChild(card);
  }
}

function thermal(norm){
  const v=clamp(norm,0,1);
  if(v<0.32){const k=v/0.32;return[20+k*64,22+k*32,21+k*14];}
  if(v<0.68){const k=(v-0.32)/0.36;return[84+k*145,54+k*115,35+k*25];}
  const k=(v-0.68)/0.32;return[229+k*15,169+k*69,60+k*165];
}

function drawWaterfall(fftDb){
  if(!fftDb||!fftDb.length) return;
  const w=wfCanvas.width, h=wfCanvas.height;
  wfCtx.drawImage(wfCanvas,1,0,w-1,h,0,0,w-1,h);
  const n=fftDb.length;
  for(let y=0;y<h;y++){
    const idx=Math.min(n-1,Math.floor(((h-1-y)/h)*n));
    const norm=(fftDb[idx]+78)/72;
    const c=thermal(norm);
    wfCtx.fillStyle='rgb('+(c[0]|0)+','+(c[1]|0)+','+(c[2]|0)+')';
    wfCtx.fillRect(w-1,y,1,1);
  }
  wfCtx.fillStyle='rgba(20,22,21,0.72)';
  wfCtx.fillRect(0,0,44,h);
  wfCtx.fillStyle='#95928a';
  wfCtx.font='10px ui-monospace,monospace';
  const marks=[[80,'80'],[220,'220'],[440,'440'],[1000,'1k'],[2500,'2.5k'],[6000,'6k']];
  for(const m of marks){
    const pos=Math.log(m[0]/40)/Math.log(8000/40);
    const y=Math.round(h-pos*h);
    if(y>8&&y<h-6) wfCtx.fillText(m[1],4,y+3);
  }
}

function drawWaveform(peaks){
  const w=oscCanvas.width, h=oscCanvas.height;
  oscCtx.fillStyle='#141615';
  oscCtx.fillRect(0,0,w,h);
  oscCtx.strokeStyle='#2f3431';
  oscCtx.lineWidth=1;
  oscCtx.beginPath();
  oscCtx.moveTo(0,h/2);
  oscCtx.lineTo(w,h/2);
  oscCtx.stroke();
  if(!peaks||!peaks.length) return;
  oscCtx.strokeStyle='#e5a93c';
  oscCtx.lineWidth=1.5;
  oscCtx.beginPath();
  const denom=peaks.length-1||1;
  for(let i=0;i<peaks.length;i++){
    const x=(i/denom)*w;
    const y=h/2-clamp(peaks[i],-1,1)*(h*0.44);
    if(i===0) oscCtx.moveTo(x,y); else oscCtx.lineTo(x,y);
  }
  oscCtx.stroke();
}

function drawMiniSpec(canvas,vals,color){
  const ctx=canvas.getContext('2d'), w=canvas.width, h=canvas.height;
  ctx.fillStyle='#111312';
  ctx.fillRect(0,0,w,h);
  if(!vals||!vals.length) return;
  const bw=w/vals.length;
  ctx.fillStyle=color;
  for(let i=0;i<vals.length;i++){
    const norm=clamp((vals[i]+72)/66,0,1);
    const bh=Math.max(1,norm*(h-2));
    ctx.fillRect(i*bw,h-bh,Math.max(1,bw-1),bh);
  }
}

function renderFreqRows(items){
  const tbody=$('freqRows');
  clear(tbody);
  for(const df of (items||[]).slice(0,6)){
    const err=Number(df.cents_error)||0;
    const pct=clamp(50+err,0,100);
    const dotCol=Math.abs(err)<10?'#63aa71':(Math.abs(err)<25?'#e5a93c':'#c94d3b');
    tbody.appendChild(mk('tr',null,
      mk('td',null,(Number(df.freq_hz)||0).toFixed(1)),
      mk('td',null,df.note_name||'--'),
      mk('td',null,df.nearest_midi!=null?String(df.nearest_midi):'--'),
      mk('td',null,
        mk('div',{className:'cents-track'},
          mk('div',{className:'cents-mid'}),
          mk('div',{className:'cents-dot',style:{left:pct+'%',background:dotCol}})
        )
      ),
      mk('td',null,df.db_fs!=null?Number(df.db_fs).toFixed(1):'--')
    ));
  }
}

function renderActivePills(items){
  const nr=$('activeNotes');
  clear(nr);
  for(const a of (items||[]).slice(0,10)){
    nr.appendChild(mk('span',{className:'pill'},
      (a.note_name||midiName(a.midi_pitch))+' '+Math.round(Number(a.freq_hz)||0)+'Hz'
    ));
  }
}

function applySnapshot(s){
  if(!s) return;
  S.lastSnap=s;
  if(s.track_title) $('trackTitle').textContent=s.track_title;
  if(s.tempo_bpm>0){
    S.bpm=s.tempo_bpm;
    $('bpm').textContent=s.tempo_bpm.toFixed(1);
  }
  $('keyName').textContent=(s.key&&s.key.name)||'--';
  $('chordName').textContent=(s.chord&&s.chord.symbol)||'N/C';
  $('refA4').textContent=(s.reference_a4_hz||440).toFixed(1);
  const dsp=[];
  if(s.separator_name) dsp.push(s.separator_name);
  if(s.transcriber_name) dsp.push(s.transcriber_name);
  $('dspBackends').textContent=dsp.join(' + ');
  if(s.total_duration_sec>0){
    S.durationSec=s.total_duration_sec;
    $('timeTot').textContent=fmtTime(S.durationSec);
  }
  if(S.audioMode==='sse'){
    S.sseCursorSec=Number(s.time_sec)||0;
  }
  if(S.liveMode!=='none'||S.recActive) return;
  $('lvlDb').textContent=(s.db_fs!=null?Number(s.db_fs):-96).toFixed(1)+' dB';
  drawWaterfall(s.spectrum&&s.spectrum.fft_db);
  drawWaveform(s.waveform_peaks);
  if(s.decomposition){
    const d=s.decomposition;
    const hp=Math.round((d.harmonic_ratio||0)*100);
    const pp=Math.round((d.percussive_ratio||0)*100);
    const np=Math.max(0,100-hp-pp);
    $('hpnH').style.width=hp+'%';
    $('hpnP').style.width=pp+'%';
    $('hpnN').style.width=np+'%';
    $('hpnText').textContent='H:'+hp+'% P:'+pp+'% N:'+np+'%';
    $('flatBadge').textContent='flat='+(d.spectral_flatness||0).toFixed(2);
    for(const st of (d.stems||[])){
      const pct=Math.round((st.energy_ratio||0)*100);
      const pctEl=$('stPct-'+st.name), barEl=$('stBar-'+st.name), cv=$('stSpec-'+st.name);
      if(pctEl) pctEl.textContent=pct+'%';
      if(barEl) barEl.style.width=clamp(pct,0,100)+'%';
      if(cv) drawMiniSpec(cv,st.spectrum_db,STEM_COLORS[st.name]||'#e5a93c');
    }
  }
  renderFreqRows(s.dominant_freqs);
  renderActivePills((s.active_notes||[]).filter(a=>a.is_active_now));
  if(!S.score&&s.notation){
    loadScoreFromSnapshot(s);
  }
}
)JS";

  h += R"JS(function applyStatus(st){
  if(!st) return;
  const revChanged=st.session_rev!=null&&st.session_rev!==S.sessionRev;
  S.status=st;
  if(st.session_rev!=null) S.sessionRev=st.session_rev;
  if(st.track_title) $('trackTitle').textContent=st.track_title;
  if(st.duration_sec>0){
    S.durationSec=st.duration_sec;
    $('timeTot').textContent=fmtTime(st.duration_sec);
  }
  if(st.sample_rate>0) S.sampleRate=st.sample_rate;
  if(st.bpm>0){
    S.bpm=st.bpm;
    $('bpm').textContent=Number(st.bpm).toFixed(1);
  }
  if(st.instrument) $('selInstrument').value=st.instrument;
  if(st.separator) $('selSeparator').value=st.separator;
  if(st.transcriber) $('selTranscriber').value=st.transcriber;
  const fChip=$('chipFfmpeg'), yChip=$('chipYtdlp');
  if(st.ffmpeg_available!=null){
    fChip.classList.toggle('on',!!st.ffmpeg_available);
    fChip.textContent=st.ffmpeg_available?'ffmpeg OK':'ffmpeg off';
  }
  if(st.ytdlp_available!=null||st.ytdlp_allowed!=null){
    const yOk=!!(st.ytdlp_available&&st.ytdlp_allowed);
    yChip.classList.toggle('on',yOk);
    yChip.textContent=yOk?'yt-dlp OK':(st.ytdlp_available?'yt-dlp locked':'yt-dlp off');
  }
  if(Array.isArray(st.stems)&&st.stems.length){
    S.stemsAvail=new Set(st.stems.map(x=>String(x).toLowerCase()));
    S.stemsAvail.add('mix');
    updateStemButtons();
  }
  $('statusFoot').textContent='rev '+S.sessionRev+' · '+S.sampleRate+' Hz';
  if(revChanged){
    S.snapCache.clear();
    for(const name of STEM_LIST){
      const pctEl=$('stPct-'+name), barEl=$('stBar-'+name), cv=$('stSpec-'+name);
      if(pctEl) pctEl.textContent='0%';
      if(barEl) barEl.style.width='0%';
      if(cv) drawMiniSpec(cv,[],STEM_COLORS[name]||'#e5a93c');
    }
    loadSessionAudio(S.sessionRev,false);
    fetchScore();
    fetchSnapshot(0,true);
  }
}

async function fetchStatus(){
  try{
    const res=await apiFetch('/api/status');
    if(res.ok&&res.data&&res.data.track_title!=null){
      applyStatus(res.data);
      return true;
    }
  }catch(_){}
  return false;
}

async function runReanalyze(){
  const btn=$('btnReanalyze');
  btn.disabled=true;
  setNotice('Re-analyzing track with '+$('selInstrument').value+' / '+$('selSeparator').value+' / '+$('selTranscriber').value+'\u2026','info');
  try{
    const res=await apiFetch('/api/reanalyze',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        instrument:$('selInstrument').value,
        separator:$('selSeparator').value,
        transcriber:$('selTranscriber').value
      })
    });
    if(res.ok){
      S.snapCache.clear();
      if(res.data) applyStatus(res.data);
      await fetchScore();
      setNotice('Re-analysis complete.','ok');
    }else{
      setNotice((res.data&&(res.data.error||res.data.message))||('Re-analysis failed ('+res.status+').'),'err');
    }
  }catch(e){
    setNotice('Re-analysis error: '+e.message,'err');
  }finally{
    btn.disabled=false;
  }
}
)JS";
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_JS_CORE_H_
