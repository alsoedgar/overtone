#ifndef OVT_WEB_UI_ASSETS_HTML_H_
#define OVT_WEB_UI_ASSETS_HTML_H_

#include "assets_js_audio.h"
#include "assets_js_core.h"
#include "assets_js_editor.h"
#include "assets_js_input.h"
#include "assets_js_synth.h"
#include "assets_markup.h"
#include "assets_style.h"

#include <string>

namespace overtone::web_ui {

inline std::string BuildIndexHtml() {
  std::string h;
  h.reserve(96000);
  h += R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Overtone &mdash; Studio Analyzer &amp; Score</title>
)HTML";
  AppendAssetsStyle(h);
  h += R"HTML(</head>
<body>
)HTML";
  AppendAssetsMarkup(h);
  h += R"HTML(<script>
(()=>{
)HTML";
  AppendAssetsJsCore(h);
  AppendAssetsJsSynth(h);
  AppendAssetsJsAudio(h);
  AppendAssetsJsInput(h);
  AppendAssetsJsEditor(h);
  h += R"JS(function bindKeyboard(){
  window.addEventListener('keydown',ev=>{
    const el=document.activeElement;
    if(el&&(el.tagName==='INPUT'||el.tagName==='SELECT'||el.tagName==='TEXTAREA'||el.isContentEditable)) return;
    if(ev.code==='Space'){ev.preventDefault();togglePlay();return;}
    if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==='z'){
      ev.preventDefault();
      if(ev.shiftKey) redoEdit(); else undoEdit();
      return;
    }
    if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==='y'){
      ev.preventDefault();
      redoEdit();
      return;
    }
    if(ev.key==='ArrowLeft'){ev.preventDefault();selectRelative(-1);return;}
    if(ev.key==='ArrowRight'){ev.preventDefault();selectRelative(1);return;}
    if(ev.key==='ArrowUp'){ev.preventDefault();nudgePitch(ev.shiftKey?12:1);return;}
    if(ev.key==='ArrowDown'){ev.preventDefault();nudgePitch(ev.shiftKey?-12:-1);return;}
    if(ev.key==='Delete'||ev.key==='Backspace'){ev.preventDefault();deleteSelected();return;}
    if(ev.key==='['){ev.preventDefault();setLoopA();return;}
    if(ev.key===']'){ev.preventDefault();setLoopB();return;}
  });
}

async function boot(){
  buildStemCards();
  bindAudioEvents();
  bindInputDeck();
  bindEditorEvents();
  bindKeyboard();
  updateLoopUI();
  startTransportLoop();
  const hasStatus=await fetchStatus();
  if(!hasStatus){
    loadSessionAudio(0,false);
    await fetchScore();
  }
  await fetchSnapshot(0,true);
}
boot();
})();
)JS";
  h += R"HTML(</script>
</body>
</html>
)HTML";
  return h;
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_HTML_H_
