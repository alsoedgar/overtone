#ifndef OVT_WEB_UI_ASSETS_MARKUP_H_
#define OVT_WEB_UI_ASSETS_MARKUP_H_

#include <string>

namespace overtone::web_ui {

inline void AppendAssetsMarkup(std::string& h) {
  h += R"HTML(<header>
  <div class="brand">
    <h1>OVERTONE</h1>
    <span id="trackTitle" class="mono">Loading&hellip;</span>
  </div>
  <div class="readouts mono">
    <span>BPM <b id="bpm">--</b></span>
    <span>KEY <b id="keyName">--</b></span>
    <span>CHORD <b id="chordName">--</b></span>
    <span>A4 <b id="refA4">440.0</b></span>
    <span id="dspBackends" class="dsp-badge"></span>
  </div>
  <div class="pipe-controls">
    <select id="selInstrument" title="Instrument tuning">
      <option value="guitar">Guitar (Std)</option>
      <option value="dropd">Guitar (Drop D)</option>
      <option value="bass">Bass (4-str)</option>
      <option value="ukulele">Ukulele</option>
    </select>
    <select id="selSeparator" title="Stem separator">
      <option value="hpss">HPSS</option>
      <option value="unet">U-Net</option>
    </select>
    <select id="selTranscriber" title="Note transcriber">
      <option value="poly">Poly</option>
      <option value="yin">YIN</option>
      <option value="cnn">CNN</option>
    </select>
    <button id="btnReanalyze" class="btn-accent">Re-Analyze</button>
  </div>
</header>
<section class="input-deck" id="inputDeck">
  <div class="deck-row">
    <input id="fileInput" type="file" class="hidden" accept=".wav,.mp3,.flac,.ogg,.m4a,.opus,.webm">
    <button id="btnUpload">Load Audio</button>
    <button id="btnRecord">Record Clip</button>
    <span id="recTimer" class="rec-timer mono hidden">REC 00:00.0</span>
    <div class="deck-sep"></div>
    <button id="btnMic">Live Mic</button>
    <button id="btnTabAudio">Tab Audio</button>
    <div class="deck-sep"></div>
    <form id="urlForm" class="url-group">
      <input id="urlInput" type="text" placeholder="Song URL or search query (e.g. artist - title)">
      <label class="rights-lbl" title="Confirm you have rights to process this source">
        <input id="chkRights" type="checkbox"> Rights confirmed
      </label>
      <button id="btnUrlGo" type="submit">Go</button>
    </form>
    <div class="cap-chips mono">
      <span id="chipFfmpeg" class="cap-chip">ffmpeg</span>
      <span id="chipYtdlp" class="cap-chip">yt-dlp</span>
    </div>
  </div>
  <div id="inputNotice" class="notice info hidden">
    <span id="noticeText"></span>
    <span id="noticeLinks" class="notice-links"></span>
    <button id="noticeClose" class="notice-close" type="button">Dismiss</button>
  </div>
</section>
<main>
  <audio id="audioEl" preload="auto" class="hidden"></audio>
  <section class="transport-bay">
    <div class="transport-row">
      <button id="btnPlay" class="btn-accent" style="min-width:66px">Play</button>
      <button id="btnRestart">Restart</button>
      <select id="selSpeed" title="Playback speed">
        <option value="0.5">0.5x</option>
        <option value="0.75">0.75x</option>
        <option value="1" selected>1.0x</option>
        <option value="1.25">1.25x</option>
        <option value="1.5">1.5x</option>
        <option value="2">2.0x</option>
      </select>
      <div class="stem-row" id="stemSwitcher">
        <span class="lbl">Stem</span>
        <button data-stem="mix" class="active">Mix</button>
        <button data-stem="vocals">Vocals</button>
        <button data-stem="bass">Bass</button>
        <button data-stem="drums">Drums</button>
        <button data-stem="other">Other</button>
      </div>
      <div class="loop-row">
        <button id="btnLoopA" title="Set loop start [">Set A</button>
        <button id="btnLoopB" title="Set loop end ]">Set B</button>
        <button id="btnLoopToggle">Loop A-B</button>
        <button id="btnLoopClear">Clear A-B</button>
        <span id="loopInfo" class="loop-lbl mono"></span>
      </div>
    </div>
    <div class="scrub-row mono">
      <span id="timeCur">00:00.0</span>
      <div class="scrub-wrap">
        <div class="scrub-track"><div id="loopBand" class="loop-band hidden"></div></div>
        <input id="scrubber" type="range" min="0" max="1000" value="0">
      </div>
      <span id="timeTot">00:00.0</span>
      <span id="lvlDb" style="min-width:74px;text-align:right">-96.0 dB</span>
    </div>
  </section>
)HTML";

  h += R"HTML(  <div class="grid">
    <div style="display:grid;gap:11px">
      <div class="bay">
        <div class="bay-title">
          <span>Spectrum Waterfall (40 Hz &ndash; 8 kHz)</span>
          <span id="modeBadge" class="mono">TRACK</span>
        </div>
        <canvas id="waterfall" width="760" height="196"></canvas>
      </div>
      <div class="bay">
        <div class="bay-title">
          <span>Waveform Oscilloscope</span>
          <span id="flatBadge" class="mono">flat=0.00</span>
        </div>
        <canvas id="waveform" width="760" height="86"></canvas>
      </div>
    </div>
    <div style="display:grid;gap:11px">
      <div class="bay">
        <div class="bay-title">
          <span>Harmonic / Percussive / Noise Split</span>
          <span id="hpnText" class="mono">H:0% P:0% N:0%</span>
        </div>
        <div class="hpn-bar">
          <div id="hpnH" class="hpn-h" style="width:0%"></div>
          <div id="hpnP" class="hpn-p" style="width:0%"></div>
          <div id="hpnN" class="hpn-n" style="width:0%"></div>
        </div>
        <div class="stems" id="stemsGrid"></div>
      </div>
      <div class="bay">
        <div class="bay-title">
          <span>Detected Frequencies &amp; Tuning</span>
          <span class="mono">cents (-50 .. +50)</span>
        </div>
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
      <div class="score-head-l">
        <h2 id="scoreTitle">Score &amp; Tablature</h2>
        <span id="saveBadge" class="save-badge hidden"></span>
      </div>
      <div class="pipe-controls">
        <button data-view="both" class="active">Both</button>
        <button data-view="sheet">Sheet Music</button>
        <button data-view="tab">Guitar Tab</button>
        <button data-view="hidden">Hide</button>
        <a class="btn" href="/api/score.musicxml" download="overtone_score.musicxml">Export MusicXML</a>
        <a class="btn" href="/api/score.mid" download="overtone_score.mid">Export MIDI</a>
      </div>
    </div>
    <div class="editor-bar" id="editorBar">
      <div class="ed-group"><span id="selInfo" class="ed-sel mono">No note selected</span></div>
      <div class="ed-group">
        <span class="ed-lbl">Pitch</span>
        <button id="edOctDown">-12</button>
        <button id="edSemiDown">-1</button>
        <button id="edSemiUp">+1</button>
        <button id="edOctUp">+12</button>
      </div>
      <div class="ed-group">
        <span class="ed-lbl">Str</span>
        <button id="edStrUp" title="Move up one string (same pitch)">Str &uarr;</button>
        <button id="edStrDown" title="Move down one string (same pitch)">Str &darr;</button>
        <span class="ed-lbl" style="margin-left:4px">Fret</span>
        <input id="edFret" class="ed-fret mono" type="number" min="0" max="24" value="0">
      </div>
      <div class="ed-group">
        <span class="ed-lbl">Start</span>
        <button id="edStartMinus">-</button>
        <button id="edStartPlus">+</button>
        <span class="ed-lbl" style="margin-left:3px">Dur</span>
        <button id="edDurMinus">-</button>
        <button id="edDurPlus">+</button>
      </div>
      <div class="ed-group">
        <button id="edAdd">+ Add Note</button>
        <button id="edDel" class="btn-danger">Delete</button>
      </div>
      <div class="ed-group">
        <button id="edUndo" disabled>Undo</button>
        <button id="edRedo" disabled>Redo</button>
      </div>
      <div class="ed-group">
        <button id="edAutoFret">Auto-Fret (Viterbi)</button>
        <button id="edApplySave" class="btn-save">Apply &amp; Save</button>
      </div>
      <div class="ed-group">
        <button id="edPreview" class="active">Preview Tone</button>
        <button id="edPlayEdited" class="btn-brass">Play Edited</button>
      </div>
    </div>
    <div class="svg-wrap" id="scoreBody">
      <svg id="svgSheet" width="1120" height="162" viewBox="0 0 1120 162"></svg>
      <svg id="svgTab" width="1120" height="150" viewBox="0 0 1120 150"></svg>
    </div>
    <div class="kbd-hint mono">Keys: Space Play/Pause &middot; &larr;/&rarr; Prev/Next Note &middot; &uarr;/&darr; Pitch &plusmn;1 (Shift &plusmn;12) &middot; Del Delete &middot; Ctrl+Z/Y Undo/Redo &middot; [ / ] Set A/B Loop</div>
  </section>
</main>
<footer>
  <span>Local loopback studio analyzer. Drop WAV/MP3/FLAC/OGG/M4A/OPUS/WEBM (max 64 MB), record clips, or monitor live mic/tab audio.</span>
  <span id="statusFoot" class="mono"></span>
</footer>
)HTML";
}

}  // namespace overtone::web_ui

#endif  // OVT_WEB_UI_ASSETS_MARKUP_H_
