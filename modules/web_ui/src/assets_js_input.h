#ifndef OVT_WEB_UI_ASSETS_JS_INPUT_H_
#define OVT_WEB_UI_ASSETS_JS_INPUT_H_

#include <string>

namespace overtone::web_ui {

inline void AppendAssetsJsInput(std::string& h) {
  h += R"JS(let liveCtx=null, liveStream=null, liveAnalyser=null, liveRaf=0;
let recCtx=null, recStream=null, recNode=null, recMute=null, recRaf=0, recChunks=[], recTotal=0, recSr=44100, recStartMs=0, recTimerId=0;

function estimatePitchAc(buf,sr){
  let rms=0;
  for(let i=0;i<buf.length;i++) rms+=buf[i]*buf[i];
  rms=Math.sqrt(rms/buf.length);
  if(rms<0.008) return{freq:0,rms};
  const minLag=Math.floor(sr/1100), maxLag=Math.min(buf.length-1,Math.floor(sr/55));
  let bestLag=0, bestCorr=0;
  for(let lag=minLag;lag<=maxLag;lag++){
    let c=0,e1=0,e2=0;
    for(let i=0;i<buf.length-lag;i+=2){
      const a=buf[i], b=buf[i+lag];
      c+=a*b; e1+=a*a; e2+=b*b;
    }
    const norm=c/Math.sqrt(e1*e2+1e-9);
    if(norm>bestCorr){bestCorr=norm;bestLag=lag;}
  }
  return{freq:(bestCorr>0.80&&bestLag>0)?sr/bestLag:0,rms};
}

function renderLiveFrame(td,fd,sr){
  const bands=[];
  for(let i=0;i<48;i++){
    const hz=40*Math.pow(8000/40,i/47);
    const k=Math.min(fd.length-1,Math.max(1,Math.round(hz/(sr/2048))));
    bands.push(Math.max(-96,fd[k]));
  }
  drawWaterfall(bands);
  const peaks=[];
  for(let i=0;i<96;i++) peaks.push(td[Math.floor(i*(td.length/96))]);
  drawWaveform(peaks);
  const est=estimatePitchAc(td,sr);
  const db=est.rms>1e-5?20*Math.log10(est.rms):-96;
  $('lvlDb').textContent=db.toFixed(1)+' dB';
  if(est.freq>0){
    const mf=69+12*Math.log2(est.freq/440), mr=Math.round(mf), ce=(mf-mr)*100;
    const nm=midiName(mr);
    renderFreqRows([{freq_hz:est.freq,note_name:nm,nearest_midi:mr,cents_error:ce,db_fs:db}]);
    renderActivePills([{note_name:nm,midi_pitch:mr,freq_hz:est.freq}]);
  }else{
    renderFreqRows([]);
    renderActivePills([]);
  }
}

function stopLiveMonitor(){
  if(liveRaf) cancelAnimationFrame(liveRaf);
  liveRaf=0;
  if(liveStream) liveStream.getTracks().forEach(t=>{try{t.stop();}catch(_){}});
  if(liveCtx) try{liveCtx.close();}catch(_){}
  liveCtx=null; liveStream=null; liveAnalyser=null;
  S.liveMode='none';
  $('btnMic').classList.remove('live-on');
  $('btnMic').textContent='Live Mic';
  $('btnTabAudio').classList.remove('live-on');
  $('btnTabAudio').textContent='Tab Audio';
  if(!S.recActive){
    $('modeBadge').textContent=S.audioMode==='sse'?'SSE':'TRACK';
  }
}

function attachLiveAnalyser(stream,mode,badge){
  const AC=window.AudioContext||window.webkitAudioContext;
  liveStream=stream;
  liveCtx=new AC();
  const src=liveCtx.createMediaStreamSource(stream);
  liveAnalyser=liveCtx.createAnalyser();
  liveAnalyser.fftSize=2048;
  src.connect(liveAnalyser);
  S.liveMode=mode;
  $('modeBadge').textContent=badge;
  const td=new Float32Array(2048), fd=new Float32Array(liveAnalyser.frequencyBinCount);
  const tick=()=>{
    if(S.liveMode!==mode||!liveAnalyser) return;
    liveAnalyser.getFloatTimeDomainData(td);
    liveAnalyser.getFloatFrequencyData(fd);
    renderLiveFrame(td,fd,liveCtx.sampleRate);
    liveRaf=requestAnimationFrame(tick);
  };
  tick();
}

async function toggleLiveMic(){
  if(S.liveMode==='mic'){stopLiveMonitor();return;}
  if(S.recActive) await stopRecording(false);
  stopLiveMonitor();
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    pauseTrack();
    attachLiveAnalyser(stream,'mic','LIVE MIC');
    $('btnMic').classList.add('live-on');
    $('btnMic').textContent='Stop Mic';
    setNotice('Live microphone monitoring active (ephemeral, not uploaded).','info');
  }catch(e){
    setNotice('Microphone access unavailable: '+e.message,'err');
  }
}

async function toggleTabAudio(){
  if(S.liveMode==='tab'){stopLiveMonitor();return;}
  if(!navigator.mediaDevices||!navigator.mediaDevices.getDisplayMedia){
    setNotice('Tab/system audio capture is not supported in this browser.','warn');
    return;
  }
  if(S.recActive) await stopRecording(false);
  stopLiveMonitor();
  try{
    const stream=await navigator.mediaDevices.getDisplayMedia({video:true,audio:true});
    const audioTracks=stream.getAudioTracks();
    if(!audioTracks.length){
      stream.getTracks().forEach(t=>t.stop());
      setNotice('No audio track shared. Re-open and enable "Share tab audio" or "Share system audio".','warn');
      return;
    }
    stream.getVideoTracks().forEach(t=>{try{t.stop();}catch(_){}});
    audioTracks[0].addEventListener('ended',()=>{
      if(S.liveMode==='tab'){
        stopLiveMonitor();
        setNotice('Tab audio capture stopped.','info');
      }
    });
    pauseTrack();
    attachLiveAnalyser(stream,'tab','TAB AUDIO');
    $('btnTabAudio').classList.add('live-on');
    $('btnTabAudio').textContent='Stop Tab';
    setNotice('Live tab audio monitoring active (ephemeral, not uploaded).','info');
  }catch(e){
    setNotice('Tab audio capture cancelled or unavailable: '+e.message,'warn');
  }
}

function encodeWavPcm16(chunks,totalSamples,sampleRate){
  const buf=new ArrayBuffer(44+totalSamples*2);
  const view=new DataView(buf);
  const wrStr=(off,s)=>{for(let i=0;i<s.length;i++) view.setUint8(off+i,s.charCodeAt(i));};
  wrStr(0,'RIFF');
  view.setUint32(4,36+totalSamples*2,true);
  wrStr(8,'WAVE');
  wrStr(12,'fmt ');
  view.setUint32(16,16,true);
  view.setUint16(20,1,true);
  view.setUint16(22,1,true);
  view.setUint32(24,sampleRate,true);
  view.setUint32(28,sampleRate*2,true);
  view.setUint16(32,2,true);
  view.setUint16(34,16,true);
  wrStr(36,'data');
  view.setUint32(40,totalSamples*2,true);
  let off=44, written=0;
  for(const ch of chunks){
    for(let i=0;i<ch.length&&written<totalSamples;i++,written++,off+=2){
      const s=clamp(ch[i],-1,1);
      view.setInt16(off,s<0?s*32768:s*32767,true);
    }
  }
  return new Blob([buf],{type:'audio/wav'});
}
)JS";

  h += R"JS(function pushRecChunk(data){
  if(!S.recActive) return;
  const maxSamples=MAX_REC_SEC*recSr;
  const remain=maxSamples-recTotal;
  if(remain<=0){
    stopRecording(true);
    return;
  }
  const copy=data.length>remain?data.slice(0,remain):new Float32Array(data);
  recChunks.push(copy);
  recTotal+=copy.length;
  if(recTotal>=maxSamples) stopRecording(true);
}

async function startRecording(){
  if(S.recActive) return;
  stopLiveMonitor();
  pauseTrack();
  try{
    const stream=await navigator.mediaDevices.getUserMedia({
      audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false}
    });
    const AC=window.AudioContext||window.webkitAudioContext;
    const ctx=new AC();
    const src=ctx.createMediaStreamSource(stream);
    const analyser=ctx.createAnalyser();
    analyser.fftSize=2048;
    src.connect(analyser);
    const mute=ctx.createGain();
    mute.gain.value=0;
    mute.connect(ctx.destination);

    recCtx=ctx; recStream=stream; recMute=mute;
    recChunks=[]; recTotal=0; recSr=ctx.sampleRate;
    recStartMs=performance.now();
    S.recActive=true;

    let workletOk=false;
    if(ctx.audioWorklet&&typeof AudioWorkletNode!=='undefined'){
      try{
        const code='class OvtCap extends AudioWorkletProcessor{process(i){if(i[0]&&i[0][0])this.port.postMessage(i[0][0]);return true;}}registerProcessor("ovt-cap",OvtCap);';
        const blobUrl=URL.createObjectURL(new Blob([code],{type:'application/javascript'}));
        await ctx.audioWorklet.addModule(blobUrl);
        URL.revokeObjectURL(blobUrl);
        const node=new AudioWorkletNode(ctx,'ovt-cap');
        node.port.onmessage=ev=>{if(ev.data) pushRecChunk(ev.data);};
        src.connect(node);
        node.connect(mute);
        recNode=node;
        workletOk=true;
      }catch(_){}
    }
    if(!workletOk){
      const sp=ctx.createScriptProcessor(4096,1,1);
      sp.onaudioprocess=ev=>{pushRecChunk(ev.inputBuffer.getChannelData(0));};
      src.connect(sp);
      sp.connect(mute);
      recNode=sp;
    }

    $('btnRecord').classList.add('rec-on');
    $('btnRecord').textContent='Stop & Analyze';
    $('recTimer').classList.remove('hidden');
    $('recTimer').textContent='REC 00:00.0';
    $('modeBadge').textContent='RECORDING';
    const td=new Float32Array(2048), fd=new Float32Array(analyser.frequencyBinCount);
    const visTick=()=>{
      if(!S.recActive||!recCtx) return;
      analyser.getFloatTimeDomainData(td);
      analyser.getFloatFrequencyData(fd);
      renderLiveFrame(td,fd,recSr);
      recRaf=requestAnimationFrame(visTick);
    };
    visTick();
    recTimerId=setInterval(()=>{
      const el=(performance.now()-recStartMs)/1000;
      $('recTimer').textContent='REC '+fmtTime(Math.min(el,MAX_REC_SEC));
      if(el>=MAX_REC_SEC) stopRecording(true);
    },100);
    setNotice('Recording mono PCM16 clip (max '+MAX_REC_SEC+'s)...','warn');
  }catch(e){
    setNotice('Could not start recording: '+e.message,'err');
  }
}

async function stopRecording(upload){
  if(!S.recActive) return;
  S.recActive=false;
  if(recTimerId){clearInterval(recTimerId);recTimerId=0;}
  if(recRaf){cancelAnimationFrame(recRaf);recRaf=0;}
  const chunks=recChunks, total=recTotal, sr=recSr;
  recChunks=[]; recTotal=0;
  try{if(recNode) recNode.disconnect();}catch(_){}
  try{if(recMute) recMute.disconnect();}catch(_){}
  if(recStream) recStream.getTracks().forEach(t=>{try{t.stop();}catch(_){}});
  if(recCtx) try{await recCtx.close();}catch(_){}
  recNode=null; recMute=null; recStream=null; recCtx=null;
  $('btnRecord').classList.remove('rec-on');
  $('btnRecord').textContent='Record Clip';
  $('recTimer').classList.add('hidden');
  $('modeBadge').textContent=S.audioMode==='sse'?'SSE':'TRACK';
  if(!upload) return;
  if(total<Math.floor(sr*0.1)){
    setNotice('Recording too short; please capture at least 0.1s.','warn');
    return;
  }
  const wav=encodeWavPcm16(chunks,total,sr);
  const stamp=new Date().toISOString().replace(/[:.]/g,'-').slice(0,19);
  await uploadAudioBlob(wav,'recording-'+stamp+'.wav');
}
)JS";

  h += R"JS(async function uploadAudioBlob(blob,filename){
  if(!blob) return;
  if(blob.size>MAX_UPLOAD_BYTES){
    setNotice('File exceeds 64 MB upload limit ('+(blob.size/1048576).toFixed(1)+' MB).','err');
    return;
  }
  const params=new URLSearchParams({
    filename:filename||'audio.wav',
    instrument:$('selInstrument').value,
    sep:$('selSeparator').value,
    transcribe:$('selTranscriber').value
  });
  setNotice('Uploading and analyzing '+(filename||'audio')+' ('+(blob.size/1048576).toFixed(2)+' MB)\u2026','info');
  $('btnUpload').disabled=true;
  try{
    const res=await apiFetch('/api/upload?'+params.toString(),{
      method:'POST',
      headers:{'Content-Type':'application/octet-stream'},
      body:blob
    });
    if(res.ok){
      S.snapCache.clear();
      S.stem='mix';
      clearLoop();
      if(res.data) applyStatus(res.data);
      else await fetchStatus();
      await Promise.all([fetchScore(),fetchSnapshot(0,true)]);
      setNotice('Loaded and analyzed '+(filename||'audio')+'.','ok');
    }else{
      const msg=(res.data&&(res.data.error||res.data.message))||('Upload failed (HTTP '+res.status+').');
      setNotice(msg,'err');
    }
  }catch(e){
    setNotice('Upload error: '+e.message,'err');
  }finally{
    $('btnUpload').disabled=false;
  }
}

async function submitUrlOrSearch(ev){
  if(ev) ev.preventDefault();
  const input=($('urlInput').value||'').trim();
  if(!input){
    setNotice('Enter a song URL or search query first.','warn');
    return;
  }
  const btn=$('btnUrlGo');
  btn.disabled=true;
  setNotice('Checking source\u2026','info');
  try{
    const res=await apiFetch('/api/import-url',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        input:input,
        confirm_rights:$('chkRights').checked,
        instrument:$('selInstrument').value,
        separator:$('selSeparator').value,
        transcriber:$('selTranscriber').value
      })
    });
    const d=res.data||{};
    const rawLinks=d.search_links||d.links||[];
    const links=[];
    for(const item of rawLinks){
      if(!item) continue;
      links.push({label:item.label||item.title||item.name||item.service||'Open',url:item.url||item.href});
    }
    if(d.official_url){
      links.unshift({label:'Open Official Link',url:d.official_url});
    }
    if(d.kind==='spotify_player'){
      setNotice(d.message,'info',links,[{
        label:'Choose audio file',onClick:()=>$('fileInput').click()
      }]);
      const metaParts=[d.title,d.artist].filter(Boolean);
      if(metaParts.length||(typeof d.thumbnail_url==='string'&&d.thumbnail_url.startsWith('https://'))){
        const metaRow=document.createElement('div');
        metaRow.style.cssText='display:flex;align-items:center;gap:8px;margin-bottom:6px';
        if(typeof d.thumbnail_url==='string'&&d.thumbnail_url.startsWith('https://')){
          const img=document.createElement('img');
          img.src=d.thumbnail_url;
          img.alt='';
          img.referrerPolicy='no-referrer';
          img.style.cssText='width:40px;height:40px;object-fit:cover;border-radius:4px';
          metaRow.appendChild(img);
        }
        if(metaParts.length){
          const txt=document.createElement('span');
          txt.textContent=metaParts.join(' \u2014 ');
          metaRow.appendChild(txt);
        }
        $('noticeLinks').appendChild(metaRow);
      }
      const m=/^https:\/\/open\.spotify\.com\/(track|episode|album|playlist)\/([A-Za-z0-9]{15,32})$/.exec(d.official_url||'');
      if(m){
        const frame=document.createElement('iframe');
        frame.src='https://open.spotify.com/embed/'+m[1]+'/'+m[2];
        frame.title='Spotify player';
        frame.allow='encrypted-media; fullscreen; picture-in-picture';
        frame.style.cssText='width:100%;height:152px;border:0';
        $('noticeLinks').appendChild(frame);
      }
    }else if(d.code==='ytdlp_missing'){
      const metaParts=[d.title,d.artist].filter(Boolean);
      const extra=metaParts.length?(' ('+metaParts.join(' \u2014 ')+')'):'';
      setNotice((d.message||'yt-dlp is not installed. Re-run start-overtone.bat or ./start-overtone.sh, upload a local file, or use Capture Tab Audio.')+extra,'warn',links);
    }else if(d.code==='ytdlp_disabled'||d.code==='ytdlp_required'){
      const metaParts=[d.title,d.artist].filter(Boolean);
      const extra=metaParts.length?(' ('+metaParts.join(' \u2014 ')+')'):'';
      setNotice((d.message||'Direct URL import is disabled (--no-ytdlp is active). Restart without --no-ytdlp, upload a local file, or use Capture Tab Audio.')+extra,'warn',links);
    }else if(!res.ok){
      const metaParts=[d.title,d.artist].filter(Boolean);
      const extra=metaParts.length?(' ('+metaParts.join(' \u2014 ')+')'):'';
      setNotice((d.error||d.message||('Request failed (HTTP '+res.status+').'))+extra,'err',links);
    }else if(d.session_rev!=null||d.imported===true||d.status==='imported'){
      S.snapCache.clear();
      S.stem='mix';
      clearLoop();
      applyStatus(d);
      setNotice(d.message||('Imported '+(d.track_title||'track')+'.'),'ok',links);
    }else if(links.length){
      setNotice(d.message||'Search results ready:','info',links);
    }else{
      setNotice(d.message||'Done.','info');
    }
  }catch(e){
    setNotice('URL/search request error: '+e.message,'err');
  }finally{
    btn.disabled=false;
  }
}

function bindInputDeck(){
  $('btnUpload').onclick=()=>$('fileInput').click();
  $('fileInput').onchange=e=>{
    const f=e.target.files&&e.target.files[0];
    if(f) uploadAudioBlob(f,f.name);
    e.target.value='';
  };
  $('btnRecord').onclick=()=>{
    if(S.recActive) stopRecording(true);
    else startRecording();
  };
  $('btnMic').onclick=toggleLiveMic;
  $('btnTabAudio').onclick=toggleTabAudio;
  $('urlForm').onsubmit=submitUrlOrSearch;
  $('noticeClose').onclick=hideNotice;
  $('btnReanalyze').onclick=runReanalyze;

  const deck=$('inputDeck');
  let dragDepth=0;
  const hasFiles=dt=>dt&&Array.from(dt.types||[]).includes('Files');
  window.addEventListener('dragenter',e=>{
    if(!hasFiles(e.dataTransfer)) return;
    e.preventDefault();
    dragDepth++;
    deck.classList.add('drag-over');
  });
  window.addEventListener('dragover',e=>{
    if(!hasFiles(e.dataTransfer)) return;
    e.preventDefault();
  });
  window.addEventListener('dragleave',()=>{
    dragDepth=Math.max(0,dragDepth-1);
    if(!dragDepth) deck.classList.remove('drag-over');
  });
  window.addEventListener('drop',e=>{
    if(!hasFiles(e.dataTransfer)) return;
    e.preventDefault();
    dragDepth=0;
    deck.classList.remove('drag-over');
    const f=e.dataTransfer.files&&e.dataTransfer.files[0];
    if(f) uploadAudioBlob(f,f.name);
  });
}
)JS";
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_JS_INPUT_H_
