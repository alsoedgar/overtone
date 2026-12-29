import { drawFilm } from './lessonFilm';
import { chapterSeconds, Stage } from './lessonMotion';
import type { Lesson } from './lessons';
import { rate, samples } from '../scripts/lesson-audio.mjs';
import { encodeWavPcm16 } from './pcm';

function clock(seconds: number): string {
  return '0:' + Math.floor(seconds).toString().padStart(2, '0');
}

export function setupPlayer(host: HTMLElement, reduced: MediaQueryList) {
  host.innerHTML = `
    <div class="learn-film">
      <video playsinline preload="auto" aria-describedby="lessonCaption"></video>
      <canvas width="640" height="384" aria-hidden="true"></canvas>
    </div>
    <figcaption id="lessonCaption" aria-live="polite"></figcaption>
    <button type="button" class="learn-motion" hidden>Show animation</button>
    <div class="learn-controls">
      <button type="button" class="learn-play"></button>
      <button type="button" class="learn-sound" aria-label="Mute lesson">
        <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8"
          stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M3 9h4l5-4v14l-5-4H3z"/>
          <path class="speaker-waves" d="M16 9q3 3 0 6m3-9q6 6 0 12"/>
          <path class="speaker-off" d="m16 10 5 5m0-5-5 5"/>
        </svg>
      </button>
      <div class="learn-timeline">
        <input type="range" min="0" step="0.1" value="0" aria-label="Lesson time">
      </div>
      <span class="learn-time"></span>
      <select aria-label="Lesson speed">
        <option value="0.5">0.5×</option><option value="0.75">0.75×</option>
        <option value="1" selected>1×</option><option value="1.25">1.25×</option>
        <option value="1.5">1.5×</option>
      </select>
      <button class="learn-expand" type="button" aria-label="Full screen" hidden>
        <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true"
          fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
          <path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>
        </svg>
      </button>
    </div>
    <div class="learn-steps" role="group" aria-label="Jump to step"></div>`;

  const get = <T extends HTMLElement = HTMLElement>(selector: string) => host.querySelector<T>(selector)!;
  const video = get<HTMLVideoElement>('video');
  const steps = get('.learn-steps');
  const canvas = get<HTMLCanvasElement>('canvas');
  const stage = new Stage(canvas.getContext('2d')!);
  const play = get<HTMLButtonElement>('.learn-play');
  const seek = get<HTMLInputElement>('input');
  const mute = get<HTMLButtonElement>('.learn-sound');
  const speed = get<HTMLSelectElement>('select');
  const expand = get<HTMLButtonElement>('.learn-expand');
  const time = get('.learn-time');
  const caption = get('figcaption');
  const motion = get<HTMLButtonElement>('.learn-motion');
  let useStills = reduced.matches;
  motion.hidden = !reduced.matches;
  let lesson: Lesson;
  let cue = -1;
  let elapsed = 0;
  let url = '';
  let request: AbortController | undefined;
  let failed = false;
  let liveFilm = false;
  let active = false;
  let waiting = false;
  let frame = 0;

  if (document.fullscreenEnabled) {
    expand.hidden = false;
    expand.onclick = async () => {
      try {
        if (document.fullscreenElement === host) await document.exitFullscreen();
        else await host.requestFullscreen();
      } catch {
        expand.hidden = true;
      }
    };
    host.addEventListener('fullscreenchange', () => {
      const full = document.fullscreenElement === host;
      expand.setAttribute('aria-label', full ? 'Exit full screen' : 'Full screen');
      expand.querySelector('path')!.setAttribute('d', full ?
        'M9 3v6H3m18 0h-6V3m0 18v-6h6M3 15h6v6' : 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6');
    });
  }

  function still(): void {
    stage.clear();
    const index = Math.max(0, cue);
    const at = useStills ? (index / 2 + (lesson.stills?.[index] ?? .4)) * chapterSeconds : elapsed;
    drawFilm(stage, lesson, at);
  }

  function showFrame(): void {
    const useCanvas = useStills || liveFilm || failed || video.readyState < 2;
    video.hidden = useCanvas;
    canvas.hidden = !useCanvas;
    if (useCanvas) still();
  }

  function updatePlay(): void {
    const running = waiting || !video.paused;
    play.textContent = running ? 'Pause' : elapsed >= Number(seek.max) ? 'Replay' : 'Play';
    play.setAttribute('aria-label', play.textContent + ' lesson');
    play.classList.toggle('is-playing', running);
  }

  function render(seconds: number): void {
    elapsed = Math.min(seconds, Number(seek.max));
    const next = Math.min(lesson.steps.length * 2 - 1, Math.floor(2 * elapsed / chapterSeconds));
    const current = Math.floor(next / 2);
    if (next !== cue) {
      cue = next;
      caption.textContent = lesson.steps[current][1 + cue % 2];
      Array.from(steps.children).forEach((button, i) => {
        button.setAttribute('aria-pressed', String(i === current));
      });
      if (!canvas.hidden) still();
    }
    seek.value = String(elapsed);
    const label = clock(elapsed) + ' / ' + clock(Number(seek.max));
    if (label !== time.textContent) {
      time.textContent = label;
      seek.setAttribute('aria-valuetext', label);
    }
    if (!useStills) {
      (steps.children[current] as HTMLElement).style.setProperty('--read',
        (elapsed / chapterSeconds - current) * 100 + '%');
    }
  }

  function pause(): void {
    waiting = false;
    video.pause();
    cancelAnimationFrame(frame);
    updatePlay();
  }

  function jump(seconds: number): void {
    pause();
    if (video.readyState) video.currentTime = seconds;
    render(seconds);
    showFrame();
    updatePlay();
  }

  async function start(): Promise<void> {
    if (!active) return;
    if (elapsed >= Number(seek.max)) jump(0);
    if (failed) {
      failed = false;
      render(elapsed);
      void load();
    }
    if (!url) {
      waiting = true;
      updatePlay();
      return;
    }
    waiting = false;
    try {
      await video.play();
    } catch {
      // Browsers can require a fresh gesture after a slow first load.
      updatePlay();
    }
  }

  function tick(): void {
    render(video.currentTime);
    if (liveFilm && !useStills) still();
    if (!video.paused && !useStills) frame = requestAnimationFrame(tick);
  }

  function unavailable(): void {
    pause();
    failed = true;
    showFrame();
    caption.textContent = 'Video unavailable. Press Play to retry or use the chapters to explore still frames.';
    cue = -1;
  }

  // Use the original film timeline and sound cues even when the server
  // lacks the WebM or the browser cannot decode VP9. The WAV is the clock.
  function playFromSource(): void {
    if (liveFilm) {
      unload();
      unavailable();
      return;
    }
    const resume = waiting || !video.paused || play.classList.contains('is-playing');
    if (url) URL.revokeObjectURL(url);
    liveFilm = true;
    const pcm = samples(lesson.id);
    url = URL.createObjectURL(encodeWavPcm16([[pcm]], pcm.length, rate));
    video.src = url;
    showFrame();
    if (resume) void start();
  }

  async function load(): Promise<void> {
    if (!active || url || request || failed) return;
    const controller = new AbortController();
    request = controller;
    try {
      // The local Studio server serves a whole static file without byte
      // ranges. A typed blob gives the media element native random access.
      const response = await fetch('/lessons/' + lesson.id + '.webm', { signal: controller.signal });
      if (!response.ok) throw new Error('Missing lesson film');
      const bytes = await response.blob();
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(bytes.slice(0, bytes.size, 'video/webm'));
      video.src = url;
      video.playbackRate = Number(speed.value);
      if (waiting) void start();
    } catch {
      if (!controller.signal.aborted) playFromSource();
    } finally {
      if (request === controller) request = undefined;
    }
  }

  function unload(): void {
    pause();
    liveFilm = false;
    request?.abort();
    request = undefined;
    video.removeAttribute('src');
    video.load();
    if (url) URL.revokeObjectURL(url);
    url = '';
  }

  play.onclick = () => waiting || !video.paused ? pause() : void start();
  get('.learn-film').onclick = () => play.click();
  mute.onclick = () => {
    video.muted = !video.muted;
    mute.setAttribute('aria-label', video.muted ? 'Unmute lesson' : 'Mute lesson');
    mute.classList.toggle('is-muted', video.muted);
  };
  seek.oninput = () => jump(seek.valueAsNumber);
  speed.onchange = () => { video.playbackRate = Number(speed.value); };
  video.onloadedmetadata = () => {
    if (elapsed > 0) video.currentTime = elapsed;
    video.playbackRate = Number(speed.value);
    for (const track of video.textTracks) track.mode = 'disabled';
  };
  video.onloadeddata = showFrame;
  video.onseeked = showFrame;
  video.onplay = () => {
    updatePlay();
    cancelAnimationFrame(frame);
    tick();
  };
  video.ontimeupdate = () => {
    if (video.readyState && !video.paused && useStills) render(video.currentTime);
  };
  video.onpause = () => {
    cancelAnimationFrame(frame);
    updatePlay();
  };
  video.onended = () => {
    render(Number(seek.max));
    updatePlay();
  };
  video.onerror = () => {
    if (!video.error || !url) return;
    playFromSource();
  };
  function setStills(enabled: boolean) {
    useStills = enabled;
    motion.textContent = enabled ? 'Show animation' : 'Show still frames';
    cancelAnimationFrame(frame);
    showFrame();
    if (!video.paused) tick();
  }
  motion.onclick = () => setStills(!useStills);
  reduced.addEventListener('change', () => {
    pause();
    motion.hidden = !reduced.matches;
    setStills(reduced.matches);
  });
  new ResizeObserver(([entry]) => {
    if (entry.contentRect.width > 0) {
      stage.resize(entry.contentRect.width);
      if (!canvas.hidden) still();
    }
  }).observe(get('.learn-film'));
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) pause();
  }).observe(host.parentElement ?? host);

  function select(item: Lesson): void {
    unload();
    lesson = item;
    failed = false;
    cue = -1;
    seek.max = String(lesson.steps.length * chapterSeconds);
    video.setAttribute('aria-label', item.name + ' lesson video');
    steps.replaceChildren(...lesson.steps.map(([name], j) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.onclick = () => {
        jump(j * chapterSeconds);
        if (host.getBoundingClientRect().top < 0) host.scrollIntoView({ block: 'nearest' });
      };
      const stamp = document.createElement('span');
      stamp.textContent = clock(chapterSeconds * j);
      button.append(stamp, name);
      return button;
    }));
    jump(0);
    void load();
  }

  function visible(isVisible: boolean): void {
    active = isVisible;
    if (!active) pause();
    else void load();
  }
  return { select, visible };
}
