#ifndef OVT_WEB_UI_ASSETS_STYLE_H_
#define OVT_WEB_UI_ASSETS_STYLE_H_

#include <string>

namespace overtone::web_ui {

inline void AppendAssetsStyle(std::string& h) {
  h += R"CSS(<style>
:root{
  --chassis:#181a19; --bay:#212422; --bay2:#141615; --rule:#323734;
  --ink:#ddd7cb; --muted:#95928a; --amber:#e5a93c; --green:#63aa71;
  --copper:#c27b48; --red:#c94d3b;
  --paper:#f4eee1; --paper-alt:#ebe3d2; --paper-rule:#8d816a;
  --paper-ink:#24201a; --brass:#b37414; --alert:#8b3d2b; --ok:#466c4f;
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--chassis); color:var(--ink);
  font-family:"Segoe UI",system-ui,-apple-system,sans-serif; font-size:13px;
}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-variant-numeric:tabular-nums}
header{
  display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
  gap:10px 16px; padding:10px 18px; background:var(--bay2); border-bottom:1px solid var(--rule);
}
.brand{display:flex;align-items:baseline;gap:12px;min-width:0}
.brand h1{margin:0;font-size:15px;letter-spacing:.2em;color:var(--amber);font-weight:700}
.brand span{color:var(--ink);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:300px}
.readouts{display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:12px}
.readouts b{color:var(--amber);font-weight:600}
.dsp-badge{color:var(--muted);font-size:11px;border-left:1px solid var(--rule);padding-left:10px}
.pipe-controls{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
button,select,input[type=text],input[type=number],a.btn{
  background:var(--bay); color:var(--ink); border:1px solid var(--rule);
  padding:4px 9px; font-size:12px; border-radius:2px; cursor:pointer;
  text-decoration:none; letter-spacing:.02em; font-family:inherit;
}
input[type=text],input[type=number]{background:var(--bay2);cursor:text}
input[type=text]:focus,input[type=number]:focus,select:focus{outline:1px solid var(--amber);border-color:var(--amber)}
button:hover,select:hover,a.btn:hover{border-color:var(--amber)}
button:disabled{opacity:.42;cursor:not-allowed}
button:disabled:hover{border-color:var(--rule)}
button.active{background:var(--amber);color:#181a19;border-color:var(--amber);font-weight:600}
button.btn-accent{background:#2d261a;border-color:var(--amber);color:var(--amber);font-weight:600}
button.btn-accent:hover{background:var(--amber);color:#181a19}
button.rec-on{background:var(--red);color:#fff;border-color:var(--red);font-weight:600}
button.live-on{background:var(--green);color:#121512;border-color:var(--green);font-weight:600}
.input-deck{
  background:#1b1e1c; border-bottom:1px solid var(--rule);
  padding:8px 18px; display:flex; flex-direction:column; gap:7px;
  transition:border-color .15s,background .15s;
}
.input-deck.drag-over{background:#26231b;border-bottom-color:var(--amber);outline:1px dashed var(--amber);outline-offset:-3px}
.deck-row{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.deck-sep{width:1px;height:20px;background:var(--rule);margin:0 2px}
.rec-timer{color:var(--red);font-weight:600;font-size:12px;min-width:84px}
.url-group{display:flex;flex:1;min-width:260px;align-items:center;gap:6px}
.url-group input[type=text]{flex:1;min-width:140px}
.rights-lbl{display:flex;align-items:center;gap:4px;font-size:11px;color:var(--muted);white-space:nowrap;cursor:pointer}
.rights-lbl input{accent-color:var(--amber);margin:0}
.cap-chips{display:flex;gap:6px;margin-left:auto;font-size:10px;color:var(--muted)}
.cap-chip{border:1px solid var(--rule);padding:2px 6px;border-radius:2px;background:var(--bay2)}
.cap-chip.on{color:var(--green);border-color:#3a5940}
.notice{
  display:flex;flex-wrap:wrap;align-items:center;gap:8px;
  padding:7px 10px;border:1px solid var(--rule);background:var(--bay2);
  font-size:12px;border-radius:2px;
}
.notice.info{border-color:#4e5c52;color:var(--ink)}
.notice.ok{border-color:var(--green);color:#d7e8da}
.notice.warn{border-color:var(--amber);color:#f3d8a0}
.notice.err{border-color:var(--red);color:#f3c4bc}
.notice-links{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.notice a.btn{padding:3px 8px;font-size:11px;border-color:var(--amber);color:var(--amber)}
.notice-close{margin-left:auto;padding:2px 6px;font-size:11px}
main{padding:12px 18px 14px;display:grid;gap:11px;max-width:1460px;margin:0 auto}
.transport-bay{
  background:var(--bay);border:1px solid var(--rule);padding:8px 12px;
  display:flex;flex-direction:column;gap:8px;
}
.transport-row{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.stem-row{display:flex;align-items:center;gap:4px;margin-left:4px}
.stem-row .lbl{font-size:10px;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;margin-right:3px}
.loop-row{display:flex;align-items:center;gap:4px;margin-left:auto}
.loop-lbl{font-size:11px;color:var(--muted);margin:0 4px}
.scrub-row{display:flex;align-items:center;gap:10px}
.scrub-wrap{position:relative;flex:1;height:20px;display:flex;align-items:center}
.scrub-track{position:absolute;left:0;right:0;height:6px;background:var(--bay2);border:1px solid #2b2f2d;pointer-events:none;border-radius:1px;overflow:hidden}
.loop-band{position:absolute;top:0;bottom:0;background:rgba(229,169,60,.36);border-left:2px solid var(--amber);border-right:2px solid var(--amber)}
.scrub-wrap input[type=range]{
  position:relative;z-index:2;width:100%;margin:0;background:transparent;
  -webkit-appearance:none;appearance:none;height:20px;cursor:pointer;
}
.scrub-wrap input[type=range]::-webkit-slider-runnable-track{height:6px;background:transparent}
.scrub-wrap input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:11px;height:18px;margin-top:-6px;
  background:var(--amber);border:1px solid #181a19;border-radius:1px;
}
.scrub-wrap input[type=range]::-moz-range-track{height:6px;background:transparent}
.scrub-wrap input[type=range]::-moz-range-thumb{
  width:11px;height:18px;background:var(--amber);border:1px solid #181a19;border-radius:1px;
}
</style>)CSS";

  h += R"CSS(<style>
.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:11px}
@media(max-width:980px){.grid{grid-template-columns:1fr}}
.bay{background:var(--bay);border:1px solid var(--rule);padding:10px 12px}
.bay-title{
  display:flex;justify-content:space-between;align-items:center;
  font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);
  border-bottom:1px solid var(--rule);padding-bottom:6px;margin-bottom:8px;
}
canvas{display:block;width:100%;background:var(--bay2);border:1px solid #2b2f2d}
.hpn-bar{display:flex;height:13px;width:100%;background:var(--bay2);border:1px solid #2b2f2d;overflow:hidden;margin-bottom:8px}
.hpn-h{background:var(--green)} .hpn-p{background:var(--copper)} .hpn-n{background:#4c524e}
.stems{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.stem{background:var(--bay2);border:1px solid #2b2f2d;padding:7px 9px;cursor:pointer;transition:border-color .12s}
.stem:hover{border-color:#5a5f5b}
.stem.active{border-color:var(--amber)}
.stem-hd{display:flex;justify-content:space-between;font-size:11px;margin-bottom:4px}
.meter{height:6px;background:#2b2f2d;margin-bottom:5px}
.meter>div{height:100%;transition:width .06s linear}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:4px 6px;border-bottom:1px solid #2b2f2d;text-align:left}
th{color:var(--muted);font-weight:500;font-size:10px;text-transform:uppercase;letter-spacing:.07em}
.cents-track{position:relative;height:8px;width:110px;background:var(--bay2);border:1px solid #2b2f2d}
.cents-mid{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#595f5b}
.cents-dot{position:absolute;top:1px;bottom:1px;width:4px;background:var(--amber);transform:translateX(-50%)}
.notes-row{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px;min-height:22px}
.pill{background:#2d312e;border:1px solid var(--amber);color:var(--amber);padding:2px 7px;font-size:11px;border-radius:2px}
.score-desk{
  background:var(--paper); color:var(--paper-ink);
  border:1px solid #bfb39c; padding:11px 15px;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.55);
}
.score-head{
  display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;
  gap:8px;border-bottom:1px solid #c9bda6;padding-bottom:8px;margin-bottom:8px;
}
.score-head-l{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.score-head h2{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:16px;font-weight:600;color:var(--paper-ink)}
.save-badge{font-size:10px;padding:2px 7px;border-radius:2px;letter-spacing:.06em;text-transform:uppercase;font-weight:600}
.save-badge.dirty{background:var(--alert);color:#f9f4eb}
.save-badge.ok{background:var(--ok);color:#f9f4eb}
.score-desk button,.score-desk a.btn,.score-desk input[type=number]{
  background:var(--paper-alt);color:var(--paper-ink);border-color:#b8ab92;
}
.score-desk button:hover,.score-desk a.btn:hover{border-color:var(--paper-ink)}
.score-desk button.active{background:var(--paper-ink);color:var(--paper);border-color:var(--paper-ink)}
.score-desk button.btn-save{background:var(--ok);color:#f8f3e8;border-color:var(--ok);font-weight:600}
.score-desk button.btn-save:hover{filter:brightness(1.08)}
.score-desk button.btn-danger{color:var(--alert);border-color:#c6a49a}
.score-desk button.btn-danger:hover{background:var(--alert);color:#f8f3e8;border-color:var(--alert)}
.score-desk button.btn-brass{background:var(--brass);color:#faf5ea;border-color:var(--brass);font-weight:600}
.editor-bar{
  display:flex;flex-wrap:wrap;align-items:center;gap:5px;
  padding:6px 8px;margin-bottom:9px;background:var(--paper-alt);
  border:1px solid #c9bda6;border-radius:2px;
}
.ed-group{display:flex;align-items:center;gap:3px;padding-right:6px;margin-right:3px;border-right:1px solid #c9bda6}
.ed-group:last-child{border-right:none;margin-right:0;padding-right:0}
.ed-sel{font-size:11px;color:#4f4638;min-width:165px;font-weight:600}
.ed-lbl{font-size:10px;color:#625746;text-transform:uppercase;letter-spacing:.05em}
.ed-fret{width:46px;padding:3px 4px;font-size:12px;text-align:center}
.editor-bar button{padding:3px 7px;font-size:11px}
.svg-wrap{
  overflow-x:auto;border:1px solid #d5cab4;background:#f7f2e7;
  padding:4px 0 6px;position:relative;
}
.svg-wrap svg{display:block;cursor:crosshair}
.sc-note,.sc-tab{cursor:pointer}
.sc-note.is-sel ellipse{stroke:var(--alert)!important;stroke-width:2.4!important}
.sc-note.is-now ellipse{fill:var(--brass)!important;stroke:var(--brass)!important}
.sc-tab.is-sel rect{fill:#f1dcd4!important;stroke:var(--alert)!important;stroke-width:1.6!important}
.sc-tab.is-now rect{fill:var(--brass)!important;stroke:var(--brass)!important}
.sc-tab.is-now text{fill:#f8f3e8!important}
.kbd-hint{font-size:11px;color:#665c4b;margin-top:6px}
footer{padding:4px 18px 16px;color:var(--muted);font-size:11px;max-width:1460px;margin:0 auto;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.hidden{display:none!important}
</style>)CSS";
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_STYLE_H_
