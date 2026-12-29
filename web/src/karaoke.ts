import './karaoke.css';
import { StemMixer } from './stemMixer';
import { captionAt, type LyricLine } from './captions';
import { formatTime } from './api';

interface Part {
  name: string;
  slider: HTMLInputElement;
  level: HTMLOutputElement;
  toggle: HTMLButtonElement;
  lastVolume: number;
  solo: HTMLButtonElement;
}

export function setupKaraoke(
  host: HTMLElement, audio: HTMLAudioElement, seek: (sec: number) => void,
  openCaptions: () => void,
) {
  host.classList.add('karaoke');
  host.innerHTML = `
    <section class="panel sing-stage" aria-label="Karaoke lyrics">
      <div class="panel-head">
        <h2>Sing along</h2><button type="button" class="sing-captions">Add lyrics</button>
      </div>
      <div class="sing-scroll" role="region" aria-label="Timed lyrics"></div>
      <p class="sing-hint"></p>
    </section>
    <section class="panel sing-mix" aria-label="Karaoke mixer">
      <div class="panel-head"><h2>Backing mix</h2></div>
      <div class="sing-actions">
        <button type="button" class="sing-minus">No vocals</button>
        <button type="button" class="sing-solo">Vocals only</button>
        <button type="button" class="sing-reset">Original</button>
      </div>
      <div class="sing-parts"></div>
      <p class="sing-message" role="status"></p>
      <p>Mute a part with its speaker. Select Solo again to restore your mix. You may still hear traces of other instruments.</p>
    </section>`;
  const scroll = host.querySelector<HTMLElement>('.sing-scroll')!;
  const message = host.querySelector<HTMLElement>('.sing-message')!;
  const hint = host.querySelector<HTMLElement>('.sing-hint')!;
  const controls = host.querySelector<HTMLElement>('.sing-parts')!;
  const captions = host.querySelector<HTMLButtonElement>('.sing-captions')!;
  const minus = host.querySelector<HTMLButtonElement>('.sing-minus')!;
  const solo = host.querySelector<HTMLButtonElement>('.sing-solo')!;
  const reset = host.querySelector<HTMLButtonElement>('.sing-reset')!;
  captions.onclick = openCaptions;

  let visible = false;
  let revision = -1;
  let hasAudio = false;
  let lines: LyricLine[] = [];
  let current = -2;
  let next = -1;
  let rows: HTMLButtonElement[] = [];
  let parts: Part[] = [];
  let mixer: StemMixer | undefined;
  let loading = false;
  let resumeMix = false;
  let frame = 0;
  let isolated: Part | undefined;
  let previousLevels: string[] = [];

  function follow(): void {
    if (!visible || !rows.length) return;
    const cue = captionAt(lines, audio.currentTime);
    const index = audio.ended ? -1 : cue.current;
    if (index === current && cue.next === next) return;
    next = cue.next;
    rows[current]?.removeAttribute('aria-current');
    current = index;
    rows[index]?.setAttribute('aria-current', 'true');
    const target = rows[index] ?? rows[cue.next];
    if (target) {
      scroll.scrollTop = target.offsetTop + (target.offsetHeight - scroll.clientHeight) / 2;
    }
  }

  function displayLyrics(): void {
    scroll.replaceChildren();
    current = -2;
    rows = [];
    captions.textContent = !hasAudio ? 'Add audio' : lines.length ? 'Edit lyrics' : 'Add lyrics';
    scroll.classList.toggle('is-empty', !hasAudio || !lines.length);
    if (!hasAudio || !lines.length) {
      const title = document.createElement('strong');
      title.textContent = hasAudio ? 'Ready to sing?' : 'Choose a song to start';
      const action = document.createElement('button');
      action.textContent = hasAudio ? 'Set up lyrics' : 'Add a track';
      action.type = 'button';
      action.onclick = openCaptions;
      scroll.append(document.getElementById('view-karaoke')!.querySelector('svg')!.cloneNode(true), title, action);
      hint.textContent = hasAudio
        ? 'You can still play the backing track without lyrics.'
        : 'Load an audio file or select an analyzed song from your library.';
      return;
    }
    hint.textContent = 'Press play to sing along. Select a line to jump to it.';
    rows = lines.map((line) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = line.text;
      button.title = 'Jump to ' + formatTime(line.time_sec);
      button.onclick = () => seek(line.time_sec);
      scroll.append(button);
      return button;
    });
    follow();
  }

  function tick(): void {
    follow();
    frame = requestAnimationFrame(tick);
  }

  function play(): void {
    cancelAnimationFrame(frame);
    if (!visible || audio.ended || audio.seeking) return;
    mixer?.sync();
    if (!audio.paused) frame = requestAnimationFrame(tick);
  }

  function release(): void {
    cancelAnimationFrame(frame);
    mixer?.close();
    if (mixer) audio.muted = false;
    mixer = undefined;
    loading = false;
  }

  function refresh(): void {
    for (const part of parts) {
      const value = part.slider.valueAsNumber;
      part.level.value = value + '%';
      part.toggle.setAttribute('aria-pressed', String(value === 0));
      part.toggle.title = value > 0 ? 'Mute ' + part.name : 'Restore ' + part.name;
      if (value > 0) part.lastVolume = value;
      part.solo.setAttribute('aria-pressed', String(isolated === part));
      mixer?.setVolume(part.name, value / 100);
    }
    const voices = parts.find(p => p.name === 'vocals');
    const backing = parts.filter(p => p !== voices);
    minus.disabled = !voices || !backing.length;
    solo.disabled = !voices;
    minus.setAttribute('aria-pressed', String(resumeMix && voices?.slider.value === '0' &&
      backing.every(p => p.slider.value === '100')));
    solo.setAttribute('aria-pressed', String(resumeMix && voices?.slider.value === '100' &&
      backing.every(p => p.slider.value === '0')));
    reset.setAttribute('aria-pressed', String(!resumeMix));
    reset.disabled = !hasAudio;
    if (!hasAudio) message.textContent = 'The mixer needs an analyzed song.';
    else if (loading) message.textContent = 'Preparing your mix…';
    else if (!mixer) message.textContent = 'Original recording';
    else if (parts.every(p => p.slider.value === '0')) message.textContent = 'All parts muted';
    else message.textContent = audio.playbackRate === 1 ? 'Custom mix' : 'Custom mix. Speed also changes pitch';
  }

  function original(): void {
    release();
    resumeMix = false;
    isolated = undefined;
    for (const part of parts) part.slider.value = '100';
    refresh();
    play();
  }

  function failed(): void {
    // Never let the vocals come back unexpectedly after a stream failure.
    audio.pause();
    original();
    message.textContent = 'A part could not load. Playback paused. Adjust a part to retry.';
  }

  function prepare(): void {
    if (parts.every(p => p.slider.value === '100')) {
      original();
      return;
    }
    resumeMix = true;
    if (!mixer) {
      try {
        const ctx = new AudioContext();
        const active = new StemMixer(ctx, audio, revision, (busy) => {
          if (loading === busy) return;
          loading = busy;
          refresh();
        }, failed);
        mixer = active;
        audio.muted = true;
        void ctx.resume().catch(() => { if (mixer === active) failed(); });
      } catch {
        failed();
        return;
      }
    }
    refresh();
    mixer.sync();
  }

  function preset(vocalsOnly: boolean): void {
    isolated = undefined;
    for (const part of parts) {
      part.slider.value = (part.name === 'vocals') === vocalsOnly ? '100' : '0';
    }
    prepare();
  }
  minus.onclick = () => preset(false);
  solo.onclick = () => preset(true);
  reset.onclick = original;

  function makePart(name: string): Part {
    const row = document.createElement('div');
    const toggle = document.createElement('button');
    toggle.type = 'button';
    const label = document.createElement('span');
    label.textContent = name[0].toUpperCase() + name.slice(1);
    toggle.setAttribute('aria-label', 'Mute ' + name);
    toggle.append(document.getElementById('btnMute')!.querySelector('svg')!.cloneNode(true));
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.value = '100';
    slider.setAttribute('aria-label', name + ' volume');
    row.style.setProperty('--part-color', 'var(--stem-' + name + ', var(--accent))');
    const level = document.createElement('output');
    const isolate = document.createElement('button');
    isolate.type = 'button';
    isolate.textContent = 'Solo';
    isolate.setAttribute('aria-label', 'Solo ' + name);
    row.append(label, level, toggle, isolate, slider);
    controls.append(row);
    const part: Part = { name, slider, level, toggle, solo: isolate, lastVolume: 100 };
    isolate.onclick = () => {
      if (!isolated) previousLevels = parts.map(p => p.slider.value);
      isolated = isolated === part ? undefined : part;
      parts.forEach((p, i) => {
        p.slider.value = isolated ? (p === isolated ? '100' : '0') : previousLevels[i];
      });
      prepare();
    };
    toggle.onclick = () => {
      isolated = undefined;
      slider.value = slider.valueAsNumber > 0 ? '0' : String(part.lastVolume);
      prepare();
    };
    slider.oninput = () => { isolated = undefined; prepare(); };
    return part;
  }

  for (const event of ['seeking', 'pause', 'waiting', 'ended', 'emptied']) {
    audio.addEventListener(event, () => {
      if (!visible) return;
      cancelAnimationFrame(frame);
      mixer?.stop();
      follow();
    });
  }
  audio.addEventListener('timeupdate', () => {
    if (visible && !audio.paused && audio.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA) {
      mixer?.sync();
    }
  });
  for (const event of ['playing', 'seeked', 'ratechange']) {
    audio.addEventListener(event, () => { if (visible) { follow(); refresh(); play(); } });
  }

  return {
    update(rev: number, stems: string[], lyrics: LyricLine[], duration: number): void {
      const names = duration > 0 ? stems.filter(s => s !== 'mix') : [];
      if (revision !== rev || names.join() !== parts.map(p => p.name).join()) {
        release();
        resumeMix = false;
        isolated = undefined;
        revision = rev;
        hasAudio = duration > 0;
        controls.replaceChildren();
        parts = names.map(makePart);
        refresh();
      }
      lines = lyrics;
      if (visible) displayLyrics();
    },
    setVisible(show: boolean): void {
      if (visible === show) return;
      visible = show;
      document.body.classList.toggle('singing', show);
      if (!show) {
        release();
        return;
      }
      displayLyrics();
      refresh();
      if (resumeMix) prepare();
      play();
    },
  };
}
