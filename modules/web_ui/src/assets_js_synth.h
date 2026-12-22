#ifndef OVT_WEB_UI_ASSETS_JS_SYNTH_H_
#define OVT_WEB_UI_ASSETS_JS_SYNTH_H_

#include <string>

namespace overtone::web_ui {

inline void AppendAssetsJsSynth(std::string& h) {
  h += R"JS(let synthCtx=null, synthBus=null, synthTimers=[], synthActiveNodes=[];

function ensureSynthCtx(){
  if(!synthCtx){
    const AC=window.AudioContext||window.webkitAudioContext;
    if(!AC) return null;
    synthCtx=new AC();
    const comp=synthCtx.createDynamicsCompressor();
    comp.threshold.value=-14;
    comp.knee.value=12;
    comp.ratio.value=4;
    comp.attack.value=0.004;
    comp.release.value=0.12;
    const master=synthCtx.createGain();
    master.gain.value=0.62;
    comp.connect(master);
    master.connect(synthCtx.destination);
    synthBus=comp;
  }
  if(synthCtx.state==='suspended') synthCtx.resume().catch(()=>{});
  return synthCtx;
}

function midiToHz(midi){
  return 440*Math.pow(2,(Number(midi)-69)/12);
}

function pluckNoteAt(midi,whenSec,durSec,vel){
  const ctx=ensureSynthCtx();
  if(!ctx||!synthBus) return;
  const f=clamp(midiToHz(midi),36,2400);
  const t0=Math.max(ctx.currentTime,whenSec);
  const d=clamp(durSec||0.6,0.12,4.0);
  const v=clamp(vel!=null?vel:0.75,0.08,1.0);

  const bodyFilter=ctx.createBiquadFilter();
  bodyFilter.type='lowpass';
  const bright=clamp(f*6.5,520,5200);
  bodyFilter.frequency.setValueAtTime(bright,t0);
  bodyFilter.frequency.exponentialRampToValueAtTime(Math.max(240,f*1.85),t0+Math.min(d,0.85));
  bodyFilter.Q.value=1.2;

  const env=ctx.createGain();
  env.gain.setValueAtTime(0.0001,t0);
  env.gain.linearRampToValueAtTime(v*0.36,t0+0.007);
  env.gain.exponentialRampToValueAtTime(Math.max(0.002,v*0.14),t0+Math.min(d*0.35,0.22));
  env.gain.exponentialRampToValueAtTime(0.0001,t0+d+0.08);

  const osc1=ctx.createOscillator();
  osc1.type='triangle';
  osc1.frequency.setValueAtTime(f,t0);

  const osc2=ctx.createOscillator();
  osc2.type='sawtooth';
  osc2.frequency.setValueAtTime(f,t0);
  osc2.detune.value=2.8;
  const g2=ctx.createGain();
  g2.gain.value=0.22;

  const osc3=ctx.createOscillator();
  osc3.type='sine';
  osc3.frequency.setValueAtTime(f*2,t0);
  const g3=ctx.createGain();
  g3.gain.setValueAtTime(0.28,t0);
  g3.gain.exponentialRampToValueAtTime(0.001,t0+Math.min(d,0.32));

  const pickLen=Math.max(64,Math.floor(ctx.sampleRate*0.018));
  const noiseBuf=ctx.createBuffer(1,pickLen,ctx.sampleRate);
  const ch=noiseBuf.getChannelData(0);
  for(let i=0;i<pickLen;i++){
    ch[i]=(Math.random()*2-1)*(1-i/pickLen);
  }
  const noise=ctx.createBufferSource();
  noise.buffer=noiseBuf;
  const nGain=ctx.createGain();
  nGain.gain.value=v*0.24;

  osc1.connect(bodyFilter);
  osc2.connect(g2); g2.connect(bodyFilter);
  osc3.connect(g3); g3.connect(bodyFilter);
  noise.connect(nGain); nGain.connect(bodyFilter);
  bodyFilter.connect(env);
  env.connect(synthBus);

  const stopAt=t0+d+0.12;
  osc1.start(t0); osc2.start(t0); osc3.start(t0); noise.start(t0);
  osc1.stop(stopAt); osc2.stop(stopAt); osc3.stop(stopAt); noise.stop(t0+0.025);
  synthActiveNodes.push(osc1,osc2,osc3);
  osc1.onended=()=>{
    const i=synthActiveNodes.indexOf(osc1);
    if(i>=0) synthActiveNodes.splice(i,1);
    try{bodyFilter.disconnect();env.disconnect();}catch(_){}
  };
}

function previewNote(midi,durSec,vel){
  if(!S.previewTone) return;
  const ctx=ensureSynthCtx();
  if(!ctx) return;
  pluckNoteAt(midi,ctx.currentTime+0.005,durSec||0.5,vel!=null?vel:0.75);
}

function stopEditedPlayback(){
  for(const tid of synthTimers) clearTimeout(tid);
  synthTimers=[];
  const now=synthCtx?synthCtx.currentTime:0;
  for(const node of synthActiveNodes){
    try{node.stop(now+0.02);}catch(_){}
  }
  synthActiveNodes=[];
  S.editedPlaying=false;
  const btn=$('edPlayEdited');
  if(btn){
    btn.textContent='Play Edited';
    btn.classList.remove('active');
  }
}

function togglePlayEdited(){
  if(S.editedPlaying){
    stopEditedPlayback();
    return;
  }
  if(!S.score||!S.score.tab_notes||!S.score.tab_notes.length){
    setNotice('No notes in the score to play.','warn');
    return;
  }
  pauseTrack();
  const ctx=ensureSynthCtx();
  if(!ctx) return;
  const startSec=getPlayheadSec()>=Math.max(0.1,S.durationSec-0.25)?0:getPlayheadSec();
  const notes=S.score.tab_notes.slice().sort((a,b)=>(a.tick-b.tick)||(a.string_number-b.string_number))
    .map(tn=>({
      tn,
      start:tickToSec(tn.tick),
      dur:Math.max(0.16,tickToSec(tn.tick+Math.max(1,tn.duration_ticks))-tickToSec(tn.tick))
    }))
    .filter(item=>item.start+item.dur>=startSec);
  if(!notes.length){
    setNotice('Playhead is past all notes; restarting from 00:00.0.','info');
    seekTo(0);
    return;
  }
  let maxEnd=startSec+0.4;
  for(const item of notes) maxEnd=Math.max(maxEnd,item.start+item.dur);
  const tBase=ctx.currentTime+0.05;
  let nextIdx=0;
  const lookaheadSec=0.18;
  S.editedPlaying=true;
  const btn=$('edPlayEdited');
  btn.textContent='Stop Edited';
  btn.classList.add('active');

  const pump=()=>{
    if(!S.editedPlaying) return;
    const elapsed=ctx.currentTime-tBase;
    const curSec=startSec+Math.max(0,elapsed);
    updateScorePlayhead(curSec,false);
    while(nextIdx<notes.length&&notes[nextIdx].start<=curSec+lookaheadSec){
      const item=notes[nextIdx++];
      const rel=Math.max(0,item.start-startSec);
      pluckNoteAt(item.tn.midi_pitch,tBase+rel,item.dur,item.tn.velocity!=null?item.tn.velocity:0.78);
    }
    if(curSec>=maxEnd+0.15){
      stopEditedPlayback();
      return;
    }
    synthTimers=[setTimeout(pump,30)];
  };
  pump();
}
)JS";
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_JS_SYNTH_H_
