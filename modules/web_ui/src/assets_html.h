#ifndef OVT_WEB_UI_ASSETS_HTML_H_
#define OVT_WEB_UI_ASSETS_HTML_H_

#include <string>

namespace overtone::web_ui {

inline std::string BuildIndexHtml() {
  std::string h;
  h.reserve(24000);
  h += R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Overtone — Studio Analyzer &amp; Score</title>
<style>
:root{
  --chassis:#181a19; --bay:#212422; --bay2:#141615; --rule:#323734;
  --ink:#ddd7cb; --muted:#95928a; --amber:#e5a93c; --green:#63aa71;
  --copper:#c27b48; --red:#c94d3b;
  --paper:#f4eee1; --paper-rule:#8d816a; --paper-ink:#24201a;
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--chassis); color:var(--ink);
  font-family:"Segoe UI",system-ui,-apple-system,sans-serif; font-size:13px;
}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-variant-numeric:tabular-nums}
header{
  display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
  gap:12px; padding:12px 18px; background:#141615; border-bottom:1px solid var(--rule);
}
.brand{display:flex;align-items:baseline;gap:12px}
.brand h1{margin:0;font-size:15px;letter-spacing:.18em;color:var(--amber);font-weight:700}
.brand span{color:var(--muted);font-size:12px}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
button,select,a.btn{
  background:var(--bay); color:var(--ink); border:1px solid var(--rule);
  padding:5px 10px; font-size:12px; border-radius:2px; cursor:pointer;
  text-decoration:none; letter-spacing:.03em;
}
button:hover,select:hover,a.btn:hover{border-color:var(--amber)}
button.active{background:var(--amber);color:#181a19;border-color:var(--amber);font-weight:600}
button.mic-on{background:var(--red);color:#fff;border-color:var(--red);font-weight:600}
.readouts{display:flex;gap:14px;align-items:center;font-size:12px}
.readouts b{color:var(--amber);font-weight:600}
main{padding:14px 18px;display:grid;gap:12px;max-width:1440px;margin:0 auto}
.scrub-row{display:flex;align-items:center;gap:10px;background:var(--bay);border:1px solid var(--rule);padding:8px 12px}
.scrub-row input[type=range]{flex:1;accent-color:var(--amber)}
.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:12px}
@media(max-width:960px){.grid{grid-template-columns:1fr}}
.bay{background:var(--bay);border:1px solid var(--rule);padding:10px 12px}
.bay-title{
  display:flex;justify-content:space-between;align-items:center;
  font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);
  border-bottom:1px solid var(--rule);padding-bottom:6px;margin-bottom:8px;
}
canvas{display:block;width:100%;background:var(--bay2);border:1px solid #2b2f2d}
.hpn-bar{display:flex;height:14px;width:100%;background:var(--bay2);border:1px solid #2b2f2d;overflow:hidden;margin-bottom:8px}
.hpn-h{background:var(--green)} .hpn-p{background:var(--copper)} .hpn-n{background:#4c524e}
.stems{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.stem{background:var(--bay2);border:1px solid #2b2f2d;padding:7px 9px}
.stem-hd{display:flex;justify-content:space-between;font-size:11px;margin-bottom:4px}
.meter{height:6px;background:#2b2f2d;margin-bottom:5px}
.meter>div{height:100%;transition:width .06s linear}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:4px 6px;border-bottom:1px solid #2b2f2d;text-align:left}
th{color:var(--muted);font-weight:500;font-size:11px;text-transform:uppercase;letter-spacing:.06em}
.cents-track{position:relative;height:8px;width:110px;background:#141615;border:1px solid #2b2f2d}
.cents-mid{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#595f5b}
.cents-dot{position:absolute;top:1px;bottom:1px;width:4px;background:var(--amber);transform:translateX(-50%)}
.notes-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;min-height:24px}
.pill{background:#2d312e;border:1px solid var(--amber);color:var(--amber);padding:2px 7px;font-size:11px;border-radius:2px}
.score-desk{
  background:var(--paper); color:var(--paper-ink);
  border:1px solid #bfb39c; padding:12px 16px;
}
.score-head{
  display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;
  gap:8px;border-bottom:1px solid #c9bda6;padding-bottom:8px;margin-bottom:10px;
}
.score-head h2{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:16px;font-weight:600;color:var(--paper-ink)}
.score-head button,.score-head a.btn{background:#ebe3d2;color:var(--paper-ink);border-color:#b8ab92}
.score-head button.active{background:var(--paper-ink);color:var(--paper);border-color:var(--paper-ink)}
.svg-wrap{overflow-x:auto}
footer{padding:6px 18px 16px;color:var(--muted);font-size:11px;max-width:1440px;margin:0 auto}
.hidden{display:none!important}
</style>
</head>
<body>
)HTML";

  h += R"HTML(<header>
  <div class="brand">
    <h1>OVERTONE</h1>
    <span id="trackTitle" class="mono">Loading...</span>
  </div>
  <div class="readouts mono">
    <span>BPM <b id="bpm">--</b></span>
    <span>KEY <b id="keyName">--</b></span>
    <span>CHORD <b id="chordName">--</b></span>
    <span>A4 <b id="refA4">440.0</b></span>
    <span id="dspBackends" style="color:var(--muted)"></span>
  </div>
  <div class="controls">
    <button id="btnPlay">Pause</button>
    <button id="btnRestart">Restart</button>
    <select id="selSpeed" title="Playback speed">
      <option value="0.5">0.5x</option>
      <option value="1" selected>1.0x</option>
      <option value="1.5">1.5x</option>
      <option value="2">2.0x</option>
    </select>
    <button id="btnMic">Mic Input</button>
  </div>
</header>
<main>
  <div class="scrub-row mono">
    <span id="timeCur">00:00.0</span>
    <input id="scrubber" type="range" min="0" max="1000" value="0">
    <span id="timeTot">00:00.0</span>
    <span id="lvlDb" style="min-width:74px;text-align:right">-96.0 dB</span>
  </div>
  <div class="grid">
    <div style="display:grid;gap:12px">
      <div class="bay">
        <div class="bay-title"><span>Spectrum Waterfall (40 Hz &ndash; 8 kHz)</span><span id="modeBadge" class="mono">TRACK</span></div>
        <canvas id="waterfall" width="760" height="190"></canvas>
      </div>
      <div class="bay">
        <div class="bay-title"><span>Waveform Oscilloscope</span><span id="flatBadge" class="mono">flat=0.00</span></div>
        <canvas id="waveform" width="760" height="84"></canvas>
      </div>
    </div>
    <div style="display:grid;gap:12px">
      <div class="bay">
        <div class="bay-title"><span>Harmonic / Percussive / Noise Split</span><span id="hpnText" class="mono">H:0% P:0% N:0%</span></div>
        <div class="hpn-bar"><div id="hpnH" class="hpn-h" style="width:0%"></div><div id="hpnP" class="hpn-p" style="width:0%"></div><div id="hpnN" class="hpn-n" style="width:0%"></div></div>
        <div class="stems" id="stemsGrid"></div>
      </div>
      <div class="bay">
        <div class="bay-title"><span>Detected Frequencies &amp; Tuning</span><span class="mono">cents (-50 .. +50)</span></div>
        <table>
          <thead><tr><th>Hz</th><th>Note</th><th>MIDI</th><th>Tuning</th><th>dBFS</th></tr></thead>
          <tbody id="freqRows" class="mono"></tbody>
        </table>
        <div class="notes-row mono" id="activeNotes"></div>
      </div>
    </div>
  </div>
  <section class="score-desk" id="scoreDesk">
    <div class="score-head">
      <h2 id="scoreTitle">Score &amp; Tablature</h2>
      <div class="controls">
        <button data-view="both" class="active">Both</button>
        <button data-view="sheet">Sheet Music</button>
        <button data-view="tab">Guitar Tab</button>
        <button data-view="hidden">Hide</button>
        <a class="btn" href="/api/score.musicxml" download="overtone_score.musicxml">Export MusicXML</a>
      </div>
    </div>
    <div class="svg-wrap" id="scoreBody">
      <svg id="svgSheet" width="1120" height="150" viewBox="0 0 1120 150"></svg>
      <svg id="svgTab" width="1120" height="146" viewBox="0 0 1120 146"></svg>
    </div>
  </section>
</main>
<footer>Local loopback analyzer. Input files: WAV natively, or MP3/FLAC/OGG/M4A when ffmpeg is on PATH. Use Mic Input above for live browser audio capture.</footer>
)HTML";

  h += R"HTML(<script>
(()=>{
const STEM_COLORS={vocals:'#e5a93c',bass:'#c27b48',drums:'#c94d3b',other:'#63aa71'};
const NOTE_NAMES=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
const DIATONIC=[0,0,1,1,2,3,3,4,4,5,5,6];
let scoreView='both', playing=true, dragging=false, lastSnap=null;
let micActive=false, micCtx=null, micStream=null, micAnalyser=null, micRaf=0;

const $=id=>document.getElementById(id);
const wfCanvas=$('waterfall'), wfCtx=wfCanvas.getContext('2d');
const oscCanvas=$('waveform'), oscCtx=oscCanvas.getContext('2d');
wfCtx.fillStyle='#141615'; wfCtx.fillRect(0,0,wfCanvas.width,wfCanvas.height);

const stemsGrid=$('stemsGrid');
['vocals','bass','drums','other'].forEach(name=>{
  const el=document.createElement('div'); el.className='stem';
  el.innerHTML=`<div class="stem-hd mono"><span>${name.toUpperCase()}</span><span id="stPct-${name}">0%</span></div>`+
    `<div class="meter"><div id="stBar-${name}" style="width:0%;background:${STEM_COLORS[name]}"></div></div>`+
    `<canvas id="stSpec-${name}" width="220" height="28"></canvas>`;
  stemsGrid.appendChild(el);
});

document.querySelectorAll('[data-view]').forEach(btn=>{
  btn.onclick=()=>{
    scoreView=btn.dataset.view;
    document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b===btn));
    $('scoreBody').classList.toggle('hidden',scoreView==='hidden');
    $('svgSheet').classList.toggle('hidden',scoreView==='tab'||scoreView==='hidden');
    $('svgTab').classList.toggle('hidden',scoreView==='sheet'||scoreView==='hidden');
    if(lastSnap) renderNotation(lastSnap);
  };
});

async function postControl(payload){
  try{
    await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  }catch(_){}
}
$('btnPlay').onclick=()=>{playing=!playing;$('btnPlay').textContent=playing?'Pause':'Play';postControl({action:playing?'play':'pause'});};
$('btnRestart').onclick=()=>{playing=true;$('btnPlay').textContent='Pause';postControl({action:'restart'});};
$('selSpeed').onchange=e=>postControl({action:'speed',value:parseFloat(e.target.value)});
$('scrubber').oninput=()=>{dragging=true;};
$('scrubber').onchange=e=>{
  dragging=false;
  if(lastSnap && lastSnap.total_duration_sec>0){
    postControl({action:'seek',time_sec:(parseFloat(e.target.value)/1000)*lastSnap.total_duration_sec});
  }
};

function fmtTime(s){
  const t=Math.max(0,Math.round(s*10));
  const m=Math.floor(t/600), sec=Math.floor(t/10)%60, d=t%10;
  return String(m).padStart(2,'0')+':'+String(sec).padStart(2,'0')+'.'+d;
}
function thermal(norm){
  const v=Math.max(0,Math.min(1,norm));
  if(v<0.35){const k=v/0.35;return[20+k*56,22+k*30,21+k*12];}
  if(v<0.72){const k=(v-0.35)/0.37;return[76+k*153,52+k*117,33+k*27];}
  const k=(v-0.72)/0.28;return[229+k*19,169+k*69,60+k*158];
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
    wfCtx.fillStyle=`rgb(${c[0]|0},${c[1]|0},${c[2]|0})`;
    wfCtx.fillRect(w-1,y,1,1);
  }
}
function drawWaveform(peaks){
  const w=oscCanvas.width, h=oscCanvas.height;
  oscCtx.fillStyle='#141615'; oscCtx.fillRect(0,0,w,h);
  oscCtx.strokeStyle='#2f3431'; oscCtx.beginPath(); oscCtx.moveTo(0,h/2); oscCtx.lineTo(w,h/2); oscCtx.stroke();
  if(!peaks||!peaks.length) return;
  oscCtx.strokeStyle='#e5a93c'; oscCtx.lineWidth=1.5; oscCtx.beginPath();
  for(let i=0;i<peaks.length;i++){
    const x=(i/(peaks.length-1||1))*w;
    const y=h/2 - Math.max(-1,Math.min(1,peaks[i]))*(h*0.44);
    if(i===0) oscCtx.moveTo(x,y); else oscCtx.lineTo(x,y);
  }
  oscCtx.stroke();
}
function drawMiniSpec(canvas,vals,color){
  const ctx=canvas.getContext('2d'), w=canvas.width, h=canvas.height;
  ctx.fillStyle='#111312'; ctx.fillRect(0,0,w,h);
  if(!vals||!vals.length) return;
  const bw=w/vals.length; ctx.fillStyle=color;
  for(let i=0;i<vals.length;i++){
    const norm=Math.max(0,Math.min(1,(vals[i]+72)/66));
    const bh=Math.max(1,norm*(h-2));
    ctx.fillRect(i*bw,h-bh,Math.max(1,bw-1),bh);
  }
}
)HTML";

  h += R"HTML(function svgEl(tag,attrs,text){
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const k in attrs) el.setAttribute(k,String(attrs[k]));
  if(text!==undefined) el.textContent=text;
  return el;
}
function renderNotation(s){
  const n=s.notation; if(!n) return;
  const x0=58, x1=1096, spanW=x1-x0;
  const start=n.start_tick||0, win=Math.max(1,n.window_ticks||32);
  const div=Math.max(1,n.divisions||4), bpm=Math.max(1,n.beats_per_measure||4);
  const measTicks=div*bpm;
  const tickX=t=>x0+((t-start)/win)*spanW;
  const phX=tickX(n.playhead_tick||0);

  if(scoreView==='both'||scoreView==='sheet'){
    const svg=$('svgSheet'); svg.innerHTML='';
    const top=42, step=11;
    for(let i=0;i<5;i++) svg.appendChild(svgEl('line',{x1:x0-28,x2:x1,y1:top+i*step,y2:top+i*step,stroke:'#8d816a','stroke-width':1}));
    svg.appendChild(svgEl('text',{x:x0-24,y:top+33,'font-family':'Georgia,serif','font-size':40,fill:'#24201a'},'\u{1D11E}'));
    svg.appendChild(svgEl('text',{x:x0-4,y:top+19,'font-family':'Georgia,serif','font-size':14,'font-weight':'bold',fill:'#24201a'},bpm));
    svg.appendChild(svgEl('text',{x:x0-4,y:top+37,'font-family':'Georgia,serif','font-size':14,'font-weight':'bold',fill:'#24201a'},n.beat_type||4));
    for(let t=Math.ceil(start/measTicks)*measTicks;t<=start+win;t+=measTicks){
      const bx=tickX(t);
      svg.appendChild(svgEl('line',{x1:bx,x2:bx,y1:top,y2:top+4*step,stroke:'#6f634f','stroke-width':1.1}));
    }
    const notes=n.notes||[];
    for(const q of notes){
      if(q.start_tick<start||q.start_tick>start+win) continue;
      const nx=tickX(q.start_tick);
      const oct=Math.floor(q.midi_pitch/12)-1, pc=q.midi_pitch%12;
      const pos=oct*7+DIATONIC[pc]; // C4(60)->28, E4(64)->30
      const ny=top+4*step - (pos-30)*(step/2);
      const filled=q.duration_ticks<div*2;
      svg.appendChild(svgEl('ellipse',{cx:nx,cy:ny,rx:5.2,ry:3.9,fill:filled?'#24201a':'#f4eee1',stroke:'#24201a','stroke-width':1.4,transform:`rotate(-18 ${nx} ${ny})`}));
      const stemUp=pos<34;
      svg.appendChild(svgEl('line',{x1:stemUp?nx+4.8:nx-4.8,x2:stemUp?nx+4.8:nx-4.8,y1:ny,y2:stemUp?ny-26:ny+26,stroke:'#24201a','stroke-width':1.2}));
      for(let ly=top+5*step;ly<=ny+1;ly+=step) svg.appendChild(svgEl('line',{x1:nx-8,x2:nx+8,y1:ly,y2:ly,stroke:'#6f634f','stroke-width':1}));
      for(let ly=top-step;ly>=ny-1;ly-=step) svg.appendChild(svgEl('line',{x1:nx-8,x2:nx+8,y1:ly,y2:ly,stroke:'#6f634f','stroke-width':1}));
    }
    if(phX>=x0-2&&phX<=x1+2) svg.appendChild(svgEl('line',{x1:phX,x2:phX,y1:top-16,y2:top+4*step+16,stroke:'#b37414','stroke-width':2}));
  }

  if(scoreView==='both'||scoreView==='tab'){
    const svg=$('svgTab'); svg.innerHTML='';
    const opens=n.open_midi||[64,59,55,50,45,40];
    const nStr=opens.length, top=28, step=18;
    const bot=top+(nStr-1)*step;
    svg.setAttribute('height',String(bot+24)); svg.setAttribute('viewBox',`0 0 1120 ${bot+24}`);
    for(let i=0;i<nStr;i++){
      const y=top+i*step;
      const lbl=NOTE_NAMES[opens[i]%12]+(Math.floor(opens[i]/12)-1);
      svg.appendChild(svgEl('text',{x:16,y:y+4,'font-family':'ui-monospace,monospace','font-size':11,fill:'#5e5443'},lbl));
      svg.appendChild(svgEl('line',{x1:x0-10,x2:x1,y1:y,y2:y,stroke:'#8d816a','stroke-width':1}));
    }
    for(let t=Math.ceil(start/measTicks)*measTicks;t<=start+win;t+=measTicks){
      const bx=tickX(t);
      svg.appendChild(svgEl('line',{x1:bx,x2:bx,y1:top,y2:bot,stroke:'#6f634f','stroke-width':1.1}));
    }
    for(const tn of (n.tab_notes||[])){
      if(tn.tick<start||tn.tick>start+win) continue;
      const sIdx=tn.string_number-1; if(sIdx<0||sIdx>=nStr) continue;
      const x=tickX(tn.tick), y=top+sIdx*step;
      const txt=String(tn.fret);
      svg.appendChild(svgEl('rect',{x:x-8,y:y-7,width:16,height:14,fill:'#f4eee1'}));
      svg.appendChild(svgEl('text',{x:x,y:y+4,'text-anchor':'middle','font-family':'ui-monospace,monospace','font-size':12,'font-weight':'bold',fill:'#24201a'},txt));
    }
    if(phX>=x0-2&&phX<=x1+2) svg.appendChild(svgEl('line',{x1:phX,x2:phX,y1:top-10,y2:bot+10,stroke:'#b37414','stroke-width':2}));
  }
}

function applySnapshot(s){
  lastSnap=s;
  $('trackTitle').textContent=s.track_title||'';
  $('bpm').textContent=(s.tempo_bpm||120).toFixed(1);
  $('keyName').textContent=(s.key&&s.key.name)||'--';
  $('chordName').textContent=(s.chord&&s.chord.symbol)||'N/C';
  $('refA4').textContent=(s.reference_a4_hz||440).toFixed(1);
  $('dspBackends').textContent=(s.separator_name||'')+' + '+(s.transcriber_name||'');
  $('timeCur').textContent=fmtTime(s.time_sec||0);
  $('timeTot').textContent=fmtTime(s.total_duration_sec||0);
  $('lvlDb').textContent=(s.db_fs??-96).toFixed(1)+' dB';
  if(!dragging && s.total_duration_sec>0) $('scrubber').value=Math.round((s.time_sec/s.total_duration_sec)*1000);
  drawWaterfall(s.spectrum&&s.spectrum.fft_db);
  drawWaveform(s.waveform_peaks);
  if(s.decomposition){
    const d=s.decomposition;
    const hp=Math.round((d.harmonic_ratio||0)*100), pp=Math.round((d.percussive_ratio||0)*100), np=Math.max(0,100-hp-pp);
    $('hpnH').style.width=hp+'%'; $('hpnP').style.width=pp+'%'; $('hpnN').style.width=np+'%';
    $('hpnText').textContent=`H:${hp}% P:${pp}% N:${np}%`;
    $('flatBadge').textContent=`flat=${(d.spectral_flatness||0).toFixed(2)}`;
    (d.stems||[]).forEach(st=>{
      const pct=Math.round((st.energy_ratio||0)*100);
      const pctEl=$('stPct-'+st.name), barEl=$('stBar-'+st.name), cv=$('stSpec-'+st.name);
      if(pctEl) pctEl.textContent=pct+'%';
      if(barEl) barEl.style.width=Math.max(0,Math.min(100,((st.db_fs+60)/60)*100))+'%';
      if(cv) drawMiniSpec(cv,st.spectrum_db,STEM_COLORS[st.name]||'#e5a93c');
    });
  }
  const tbody=$('freqRows'); tbody.innerHTML='';
  (s.dominant_freqs||[]).slice(0,6).forEach(df=>{
    const pct=Math.max(0,Math.min(100,50+(df.cents_error||0)));
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>${df.freq_hz.toFixed(1)}</td><td>${df.note_name}</td><td>${df.nearest_midi}</td>`+
      `<td><div class="cents-track"><div class="cents-mid"></div><div class="cents-dot" style="left:${pct}%"></div></div></td>`+
      `<td>${df.db_fs.toFixed(1)}</td>`;
    tbody.appendChild(tr);
  });
  const nr=$('activeNotes'); nr.innerHTML='';
  (s.active_notes||[]).filter(a=>a.is_active_now).slice(0,10).forEach(a=>{
    const p=document.createElement('span'); p.className='pill';
    p.textContent=`${a.note_name} ${a.freq_hz.toFixed(0)}Hz`; nr.appendChild(p);
  });
  if(scoreView!=='hidden') renderNotation(s);
}

function estimatePitchAc(buf,sr){
  let rms=0; for(let i=0;i<buf.length;i++) rms+=buf[i]*buf[i];
  rms=Math.sqrt(rms/buf.length); if(rms<0.01) return{freq:0,rms};
  const minLag=Math.floor(sr/1000), maxLag=Math.min(buf.length-1,Math.floor(sr/60));
  let bestLag=0, bestCorr=0;
  for(let lag=minLag;lag<=maxLag;lag++){
    let c=0,e1=0,e2=0;
    for(let i=0;i<buf.length-lag;i+=2){c+=buf[i]*buf[i+lag];e1+=buf[i]*buf[i];e2+=buf[i+lag]*buf[i+lag];}
    const norm=c/Math.sqrt(e1*e2+1e-9);
    if(norm>bestCorr){bestCorr=norm;bestLag=lag;}
  }
  return{freq:(bestCorr>0.82&&bestLag>0)?sr/bestLag:0,rms};
}

function stopMic(){
  micActive=false; if(micRaf) cancelAnimationFrame(micRaf);
  if(micStream) micStream.getTracks().forEach(t=>t.stop());
  if(micCtx) micCtx.close();
  micCtx=null; micStream=null; micAnalyser=null;
  $('btnMic').classList.remove('mic-on'); $('btnMic').textContent='Mic Input';
  $('modeBadge').textContent='TRACK';
}
$('btnMic').onclick=async()=>{
  if(micActive){stopMic();return;}
  try{
    micStream=await navigator.mediaDevices.getUserMedia({audio:true});
    micCtx=new (window.AudioContext||window.webkitAudioContext)();
    const src=micCtx.createMediaStreamSource(micStream);
    micAnalyser=micCtx.createAnalyser(); micAnalyser.fftSize=2048;
    src.connect(micAnalyser); micActive=true;
    $('btnMic').classList.add('mic-on'); $('btnMic').textContent='Stop Mic';
    $('modeBadge').textContent='LIVE MIC';
    const td=new Float32Array(2048), fd=new Float32Array(micAnalyser.frequencyBinCount);
    const tick=()=>{
      if(!micActive) return;
      micAnalyser.getFloatTimeDomainData(td); micAnalyser.getFloatFrequencyData(fd);
      const bands=[];
      for(let i=0;i<48;i++){
        const hz=40*Math.pow(8000/40,i/47);
        const k=Math.min(fd.length-1,Math.max(1,Math.round(hz/(micCtx.sampleRate/2048))));
        bands.push(Math.max(-96,fd[k]));
      }
      drawWaterfall(bands);
      const peaks=[]; for(let i=0;i<96;i++) peaks.push(td[Math.floor(i*(td.length/96))]);
      drawWaveform(peaks);
      const est=estimatePitchAc(td,micCtx.sampleRate);
      $('lvlDb').textContent=(est.rms>1e-5?20*Math.log10(est.rms):-96).toFixed(1)+' dB';
      if(est.freq>0){
        const mf=69+12*Math.log2(est.freq/440), mr=Math.round(mf), ce=(mf-mr)*100;
        const name=NOTE_NAMES[(mr%12+12)%12]+(Math.floor(mr/12)-1);
        $('freqRows').innerHTML=`<tr><td>${est.freq.toFixed(1)}</td><td>${name}</td><td>${mr}</td>`+
          `<td><div class="cents-track"><div class="cents-mid"></div><div class="cents-dot" style="left:${50+ce}%"></div></div></td><td>${est.rms.toFixed(2)}</td></tr>`;
        $('activeNotes').innerHTML=`<span class="pill">${name} ${est.freq.toFixed(0)}Hz</span>`;
      }
      micRaf=requestAnimationFrame(tick);
    };
    tick();
  }catch(e){alert('Microphone access unavailable: '+e.message);}
};

const es=new EventSource('/api/stream');
es.onmessage=ev=>{if(micActive) return; try{applySnapshot(JSON.parse(ev.data));}catch(_){}};
fetch('/api/snapshot').then(r=>r.json()).then(applySnapshot).catch(()=>{});
})();
</script>
</body>
</html>
)HTML";
  return h;
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_HTML_H_
