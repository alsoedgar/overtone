#ifndef OVT_WEB_UI_ASSETS_JS_AUDIO_H_
#define OVT_WEB_UI_ASSETS_JS_AUDIO_H_

#include <string>

namespace overtone::web_ui {

inline void AppendAssetsJsAudio(std::string& h) {
  h += R"JS(const audioEl=$('audioEl');
let mainRaf=0, pendingStemRestore=null;

function applyPreservePitch(el){
  try{el.preservesPitch=true;}catch(_){}
  try{el.webkitPreservesPitch=true;}catch(_){}
  try{el.mozPreservesPitch=true;}catch(_){}
}

function getPlayheadSec(){
  if(S.audioMode==='audio'&&Number.isFinite(audioEl.currentTime)){
    return audioEl.currentTime;
  }
  return S.sseCursorSec||0;
}

function syncPlayBtn(){
  const btn=$('btnPlay');
  const active=(S.audioMode==='audio')?!audioEl.paused:S.playing;
  btn.textContent=active?'Pause':'Play';
  btn.classList.toggle('active',active);
}

function updateStemButtons(){
  const btns=document.querySelectorAll('#stemSwitcher [data-stem]');
  btns.forEach(b=>{
    const st=b.dataset.stem;
    const avail=!S.stemsAvail||st==='mix'||S.stemsAvail.has(st);
    b.disabled=!avail;
    b.classList.toggle('active',st===S.stem);
  });
  for(const name of STEM_LIST){
    const card=$('stCard-'+name);
    if(card) card.classList.toggle('active',S.stem===name);
  }
}

function loadSessionAudio(rev,preserve){
  const url='/api/audio?stem='+encodeURIComponent(S.stem)+'&g='+encodeURIComponent(rev!=null?rev:S.sessionRev);
  if(preserve){
    pendingStemRestore={
      time:Number.isFinite(audioEl.currentTime)?audioEl.currentTime:0,
      rate:parseFloat($('selSpeed').value)||1,
      paused:audioEl.paused
    };
  }else{
    pendingStemRestore=null;
  }
  S.audioMode='audio';
  applyPreservePitch(audioEl);
  audioEl.src=url;
  audioEl.load();
  if($('modeBadge')&&S.liveMode==='none'&&!S.recActive){
    $('modeBadge').textContent='TRACK';
  }
  closeSse();
  updateStemButtons();
}

function openSseFallback(){
  if(S.sse) return;
  S.audioMode='sse';
  if($('modeBadge')&&S.liveMode==='none'&&!S.recActive){
    $('modeBadge').textContent='SSE';
  }
  try{
    const es=new EventSource('/api/stream');
    es.onmessage=ev=>{
      if(S.liveMode!=='none'||S.recActive) return;
      try{applySnapshot(JSON.parse(ev.data));}catch(_){}
    };
    es.onerror=()=>{};
    S.sse=es;
  }catch(_){}
  syncPlayBtn();
}

function closeSse(){
  if(S.sse){
    try{S.sse.close();}catch(_){}
    S.sse=null;
  }
}

async function postControl(payload){
  try{
    await apiFetch('/api/control',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload)
    });
  }catch(_){}
}

function pauseTrack(){
  if(S.audioMode==='audio'){
    audioEl.pause();
  }else{
    S.playing=false;
    postControl({action:'pause'});
  }
  syncPlayBtn();
}

function togglePlay(){
  if(S.editedPlaying) stopEditedPlayback();
  if(S.audioMode==='audio'){
    if(audioEl.paused){
      applyPreservePitch(audioEl);
      audioEl.playbackRate=parseFloat($('selSpeed').value)||1;
      audioEl.play().catch(()=>{
        setNotice('Browser blocked autoplay or audio failed; click Play again.','warn');
      });
    }else{
      audioEl.pause();
    }
  }else{
    S.playing=!S.playing;
    postControl({action:S.playing?'play':'pause'});
  }
  syncPlayBtn();
}

function restartTrack(){
  if(S.editedPlaying) stopEditedPlayback();
  const target=(S.loopOn&&S.loopA!==null)?S.loopA:0;
  seekTo(target);
  if(S.audioMode==='audio'){
    applyPreservePitch(audioEl);
    audioEl.play().catch(()=>{});
  }else{
    S.playing=true;
    postControl({action:'restart'});
  }
  syncPlayBtn();
}

function seekTo(sec){
  const dur=S.durationSec>0?S.durationSec:(Number.isFinite(audioEl.duration)?audioEl.duration:0);
  const clamped=dur>0?clamp(sec,0,dur):Math.max(0,sec);
  if(S.audioMode==='audio'){
    try{audioEl.currentTime=clamped;}catch(_){}
  }else{
    S.sseCursorSec=clamped;
    postControl({action:'seek',time_sec:clamped});
  }
  $('timeCur').textContent=fmtTime(clamped);
  if(dur>0) $('scrubber').value=String(Math.round((clamped/dur)*1000));
  updateScorePlayhead(clamped,true);
  fetchSnapshot(clamped,false);
}

function switchStem(stem){
  if(S.stemsAvail&&stem!=='mix'&&!S.stemsAvail.has(stem)) return;
  if(S.stem===stem) return;
  S.stem=stem;
  if(S.audioMode==='audio'){
    loadSessionAudio(S.sessionRev,true);
  }else{
    updateStemButtons();
  }
}
)JS";

  h += R"JS(function updateLoopUI(){
  const band=$('loopBand');
  const info=$('loopInfo');
  const btnT=$('btnLoopToggle');
  btnT.classList.toggle('active',S.loopOn);
  const parts=[];
  if(S.loopA!==null) parts.push('A '+fmtTime(S.loopA));
  if(S.loopB!==null) parts.push('B '+fmtTime(S.loopB));
  info.textContent=parts.join(' - ');
  if(S.durationSec>0&&S.loopA!==null&&S.loopB!==null&&S.loopB>S.loopA){
    const l=clamp((S.loopA/S.durationSec)*100,0,100);
    const r=clamp((S.loopB/S.durationSec)*100,0,100);
    band.style.left=l+'%';
    band.style.width=Math.max(0.5,r-l)+'%';
    band.classList.remove('hidden');
  }else{
    band.classList.add('hidden');
  }
  renderScoreLoopOverlay();
}

function normalizeLoopBounds(){
  if(S.loopA!==null&&S.loopB!==null&&S.loopB<S.loopA){
    const tmp=S.loopA;
    S.loopA=S.loopB;
    S.loopB=tmp;
  }
}

function setLoopA(){
  S.loopA=getPlayheadSec();
  normalizeLoopBounds();
  if(S.loopA!==null&&S.loopB!==null&&S.loopB>S.loopA) S.loopOn=true;
  updateLoopUI();
}

function setLoopB(){
  S.loopB=getPlayheadSec();
  normalizeLoopBounds();
  if(S.loopA!==null&&S.loopB!==null&&S.loopB>S.loopA) S.loopOn=true;
  updateLoopUI();
}

function toggleLoop(){
  if(S.loopA===null||S.loopB===null||S.loopB<=S.loopA){
    setNotice('Set loop points A and B first (keys [ and ]).','warn');
    return;
  }
  S.loopOn=!S.loopOn;
  updateLoopUI();
}

function clearLoop(){
  S.loopA=null;
  S.loopB=null;
  S.loopOn=false;
  updateLoopUI();
}

function cacheSnapshot(tSec,snap){
  const key=Math.round(tSec*12);
  if(S.snapCache.size>=MAX_SNAP_CACHE){
    const first=S.snapCache.keys().next().value;
    S.snapCache.delete(first);
  }
  S.snapCache.set(key,snap);
}

async function fetchSnapshot(tSec,force){
  const key=Math.round(Math.max(0,tSec)*12);
  if(!force&&S.snapCache.has(key)){
    applySnapshot(S.snapCache.get(key));
    return;
  }
  const now=performance.now();
  if(!force&&(S.snapInFlight||(now-S.lastSnapFetchMs)<83)) return;
  S.snapInFlight=true;
  S.lastSnapFetchMs=now;
  try{
    const res=await apiFetch('/api/snapshot?t='+encodeURIComponent(Math.max(0,tSec).toFixed(3)));
    if(res.ok&&res.data&&res.data.spectrum){
      cacheSnapshot(tSec,res.data);
      applySnapshot(res.data);
    }
  }catch(_){
  }finally{
    S.snapInFlight=false;
  }
}

function startTransportLoop(){
  if(mainRaf) cancelAnimationFrame(mainRaf);
  const frame=()=>{
    if(S.audioMode==='audio'&&!S.editedPlaying){
      let t=Number.isFinite(audioEl.currentTime)?audioEl.currentTime:0;
      if(S.loopOn&&!audioEl.paused&&S.loopA!==null&&S.loopB!==null&&S.loopB>S.loopA&&t>=S.loopB){
        audioEl.currentTime=S.loopA;
        t=S.loopA;
      }
      if(!S.dragging){
        $('timeCur').textContent=fmtTime(t);
        const dur=S.durationSec>0?S.durationSec:(Number.isFinite(audioEl.duration)?audioEl.duration:0);
        if(dur>0) $('scrubber').value=String(Math.round(clamp(t/dur,0,1)*1000));
      }
      if(S.liveMode==='none'&&!S.recActive){
        updateScorePlayhead(t,false);
        if(!audioEl.paused) fetchSnapshot(t,false);
      }
    }else if(S.audioMode==='sse'&&!S.editedPlaying){
      if(!S.dragging){
        $('timeCur').textContent=fmtTime(S.sseCursorSec);
        if(S.durationSec>0) $('scrubber').value=String(Math.round(clamp(S.sseCursorSec/S.durationSec,0,1)*1000));
      }
      if(S.liveMode==='none'&&!S.recActive){
        updateScorePlayhead(S.sseCursorSec,false);
      }
    }
    mainRaf=requestAnimationFrame(frame);
  };
  mainRaf=requestAnimationFrame(frame);
}

function bindAudioEvents(){
  audioEl.addEventListener('loadedmetadata',()=>{
    if(Number.isFinite(audioEl.duration)&&audioEl.duration>0){
      S.durationSec=audioEl.duration;
      $('timeTot').textContent=fmtTime(S.durationSec);
      updateLoopUI();
    }
    if(pendingStemRestore){
      const r=pendingStemRestore;
      pendingStemRestore=null;
      applyPreservePitch(audioEl);
      audioEl.playbackRate=r.rate;
      const target=Number.isFinite(audioEl.duration)?clamp(r.time,0,audioEl.duration):r.time;
      try{audioEl.currentTime=target;}catch(_){}
      if(!r.paused) audioEl.play().catch(()=>{});
    }
  });
  audioEl.addEventListener('play',()=>{if(S.editedPlaying) stopEditedPlayback();syncPlayBtn();});
  audioEl.addEventListener('pause',syncPlayBtn);
  audioEl.addEventListener('ended',syncPlayBtn);
  audioEl.addEventListener('error',()=>{
    pendingStemRestore=null;
    setNotice('Audio stream unavailable; switched to live SSE preview. Click Play or reload stem to retry.','warn');
    openSseFallback();
  });
  $('btnPlay').onclick=togglePlay;
  $('btnRestart').onclick=restartTrack;
  $('selSpeed').onchange=e=>{
    const val=parseFloat(e.target.value)||1;
    applyPreservePitch(audioEl);
    audioEl.playbackRate=val;
    if(S.audioMode==='sse') postControl({action:'speed',value:val});
  };
  $('scrubber').oninput=e=>{
    S.dragging=true;
    if(S.durationSec>0){
      $('timeCur').textContent=fmtTime((parseFloat(e.target.value)/1000)*S.durationSec);
    }
  };
  $('scrubber').onchange=e=>{
    S.dragging=false;
    if(S.durationSec>0){
      seekTo((parseFloat(e.target.value)/1000)*S.durationSec);
    }
  };
  document.querySelectorAll('#stemSwitcher [data-stem]').forEach(btn=>{
    btn.onclick=()=>switchStem(btn.dataset.stem);
  });
  $('btnLoopA').onclick=setLoopA;
  $('btnLoopB').onclick=setLoopB;
  $('btnLoopToggle').onclick=toggleLoop;
  $('btnLoopClear').onclick=clearLoop;
}
)JS";
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_JS_AUDIO_H_
