import './playground.css';
import { blue, coral, gold, mint, muted, violet, white } from './lessonMotion';
import { spectrum } from './lessonSignals';
import { rate, Signals } from './lessonSounds';
import type { Lesson } from './lessons';

type Topic = Lesson['id'];
const tau = 2 * Math.PI;
const titles: Record<Topic, string> = {
  tour: 'Mix your own track', frequencies: 'Match the pitch', stems: 'Catch the drums',
  notes: 'Find the fret', training: 'Teach the model', recognition: 'Line up the clip',
};

// One independent audio bus for the playground. Changes to it never seek,
// pause or change the volume of the movie or the track in Studio.
class Preview {
  private context?: AudioContext;
  private voices: { source: AudioBufferSourceNode; gain: GainNode }[] = [];

  stop(): void {
    for (const { source, gain } of this.voices) {
      const now = source.context.currentTime;
      gain.gain.setTargetAtTime(0, now, .006);
      source.stop(now + .04);
    }
    this.voices = [];
  }

  volume(i: number, level: number): void {
    const voice = this.voices[i];
    if (voice) voice.gain.gain.setTargetAtTime(level, voice.source.context.currentTime, .012);
  }

  play(...parts: [Signals, number][]): void {
    if (typeof AudioContext === 'undefined') return;
    this.stop();
    const ctx = this.context ??= new AudioContext();
    void ctx.resume();
    const start = ctx.currentTime + .025;
    this.voices = parts.map(([signals, volume]) => {
      const source = ctx.createBufferSource();
      const buffer = ctx.createBuffer(1, signals.pcm.length, rate);
      buffer.getChannelData(0).set(signals.pcm);
      source.buffer = buffer;
      const gain = ctx.createGain();
      gain.gain.value = volume;
      source.connect(gain).connect(ctx.destination);
      source.start(start);
      return { source, gain };
    });
  }
}

function stroke(points: number[][], color: string, width = 2): string {
  return '<polyline points="' + points.map(([x, y]) => x.toFixed(1) + ',' + y.toFixed(1)).join(' ') +
    '" fill="none" stroke="' + color + '" stroke-width="' + width + '" stroke-linecap="round" stroke-linejoin="round"/>';
}

function point(x: number, y: number, color: string, r = 5): string {
  return '<circle cx="' + x + '" cy="' + y + '" r="' + r + '" fill="' + color + '"/>';
}

function label(x: number, y: number, title: string, color: string, align = 'middle'): string {
  return '<text text-anchor="' + align + '" x="' + x + '" y="' + y + '" fill="' + color + '">' + title + '</text>';
}

function button(name: string, activate: () => void): HTMLButtonElement {
  const el = document.createElement('button');
  el.type = 'button';
  el.textContent = name;
  el.onclick = activate;
  return el;
}

function sound(length: number, write: (s: Signals) => void): Signals {
  const signals = new Signals(length);
  write(signals);
  return signals;
}

const goals = {
  tour: [[0, 100], [100, 0], [50, 75]],
  frequencies: [440, 550, 385],
  stems: [[1, 4, 6], [0, 3, 5, 7], [1, 2, 4, 7]],
  notes: [[1, 1], [0, 3], [2, 2]],
  training: [[20, 80], [90, 30], [12, 65]],
  recognition: [3, 5, 2],
};

export function setupPlayground(host: HTMLElement, reduced: MediaQueryList) {
  host.innerHTML = `
    <div class="lab-header">
      <span>Playground</span>
      <span class="lab-round"></span>
    </div>
    <h4></h4>
    <p class="lab-goal"></p>
    <div class="lab-display"></div>
    <div class="lab-inputs"></div>
    <div class="lab-actions"></div>
    <p class="lab-feedback" role="status"></p>
    <div class="lab-foot">
      <button type="button" class="lab-reset">↺ Reset</button>
      <button type="button" class="lab-next" hidden></button>
    </div>`;
  const get = (selector: string) => host.querySelector<HTMLElement>(selector)!;
  const board = get('.lab-display');
  const goal = get('.lab-goal');
  const controls = get('.lab-inputs');
  const actions = get('.lab-actions');
  const feedback = get('.lab-feedback');
  const next = get('.lab-next');
  const audio = new Preview();
  const rounds = new Map<Topic, number>();
  let topic: Topic = 'tour';
  let round = 0;
  let motion = 0;
  let finishMotion: (() => void) | undefined;
  let solved = false;

  function stop(): void {
    audio.stop();
    cancelAnimationFrame(motion);
    finishMotion?.();
    finishMotion = undefined;
  }

  function show(message: string, success = false): void {
    if (message !== feedback.textContent) feedback.textContent = message;
    if (solved === success) return;
    solved = success;
    host.classList.toggle('is-solved', solved);
    next.hidden = !solved;
    if (solved && !reduced.matches) {
      for (let i = 0; i < 12; i++) {
        const star = document.createElement('span');
        star.className = 'lab-spark';
        star.setAttribute('aria-hidden', 'true');
        star.style.background = [mint, gold, coral, blue][i % 4];
        board.append(star);
        const angle = tau * i / 12;
        star.animate([
          { transform: 'translate(0, 0) scale(.5)', opacity: 1 },
          { transform: 'translate(' + 128 * Math.cos(angle) + 'px,' +
            70 * Math.sin(angle) + 'px) rotate(240deg)', opacity: 0 },
        ], { duration: 650, easing: 'ease-out' }).onfinish = () => star.remove();
      }
    }
  }

  function plot(): (html: string) => void {
    board.innerHTML = '<svg viewBox="0 0 340 154" aria-hidden="true"></svg>';
    const svg = board.querySelector('svg')!;
    return html => { svg.innerHTML = html; };
  }

  function range(name: string, start: number, min: number, max: number, step: number, unit: string,
                 onChange: (value: number) => void): HTMLInputElement {
    const row = document.createElement('label');
    row.className = 'lab-range';
    const output = document.createElement('span');
    const input = document.createElement('input');
    input.type = 'range';
    input.setAttribute('aria-label', name);
    Object.assign(input, { min, max, step, value: start });
    const update = () => {
      output.textContent = input.value + unit;
      input.setAttribute('aria-valuetext', output.textContent);
    };
    input.oninput = () => {
      update();
      onChange(input.valueAsNumber);
    };
    update();
    row.append(name, output, input);
    controls.append(row);
    return input;
  }

  // The graph and keyboard slider use exactly the same clamped range.
  function drag(input: HTMLInputElement, pixelsPerStep: number): void {
    board.classList.add('lab-drag');
    let from = 0;
    let x = 0;
    board.onpointerdown = event => {
      if (!event.isPrimary || event.button !== 0) return;
      board.setPointerCapture(event.pointerId);
      from = input.valueAsNumber;
      x = event.clientX;
    };
    board.onpointermove = event => {
      if (!board.hasPointerCapture(event.pointerId)) return;
      const dx = (event.clientX - x) * 340 / board.getBoundingClientRect().width;
      input.valueAsNumber = Math.round(from + dx / pixelsPerStep);
      input.dispatchEvent(new Event('input'));
    };
  }

  function mixer(): void {
    const [a, b] = goals.tour[round];
    goal.textContent = ['Mute the singer and keep the drums at full volume.',
      'Make a vocal solo. Leave the voice at 100% and silence the drums.',
      'Mix a quieter singer at 50% with drums at 75%.'][round];
    const paint = plot();
    const update = () => {
      const v = voice.valueAsNumber;
      const d = drums.valueAsNumber;
      audio.volume(0, v / 100);
      audio.volume(1, d / 100);
      let scene = '';
      for (const [i, level] of [v, d].entries()) {
        const color = i ? coral : blue;
        const y = i ? 111 : 42;
        scene += label(15, y + 5, i ? 'Drums' : 'Voice', color, 'start');
        scene += stroke([[78, y], [323, y]], '#36435b', 1);
        const curve = Array.from({ length: 301 }, (_, j) => {
          const f = j / 300;
          const phase = f * 4 % 1;
          const amplitude = i ? 34 * Math.exp(-4 * phase) * Math.sin(tau * 7 * phase) :
            (17 + 8 * Math.sin(17 * f)) * Math.sin(tau * (10 * f + 6 * f * f));
          return [78 + 245 * f, y - amplitude * level / 100];
        });
        scene += stroke(curve, color + '32', 7) + stroke(curve, color, 2.5);
      }
      paint(scene);
      const hit = v === a && d === b;
      show(hit ? ['Backing track ready. The beat is all yours.', 'Just the voice. Hear each syllable more clearly.',
        'The singer sits behind the drums now.'][round] : 'Move either slider while the mix plays.', hit);
    };
    const voice = range('Voice', round === 1 ? 50 : 100, 0, 100, 5, '%', update);
    const drums = range('Drums', 100, 0, 100, 5, '%', update);
    actions.append(button('Hear mix', () => {
      audio.play([sound(4, s => s.vowel(0, 4, 196)), voice.valueAsNumber / 100],
        [sound(4, s => [0, 1, 2, 3].forEach(t => s.hit(t))), drums.valueAsNumber / 100]);
    }), button('Stop', () => audio.stop()));
    update();
  }

  function pitch(): void {
    const target = goals.frequencies[round];
    goal.textContent = 'Drag the orange peak onto the dashed target. Get within 3 Hz.';
    const paint = plot();
    const scale = 288 / 720;
    const px = (hz: number) => 26 + hz * scale;
    const update = (hz: number) => {
      const delta = hz - target;
      const hit = Math.abs(delta) <= 3;
      const curve = spectrum(hz).map((height, i) => [px(2 * i), 123 - height * 82]);
      paint(stroke([[24, 123], [318, 123]], muted, 1) +
        '<path stroke="' + mint + '" stroke-dasharray="4 4" stroke-width="2" d="M' + px(target) + ' 31v92"/>' +
        label(px(target), 21, target + ' Hz', mint) +
        stroke(curve, violet + '33', 6) + stroke(curve, violet, 2) +
        point(px(220), curve[110][1], blue) + label(px(220), 143, '220', blue) +
        point(px(hz), curve[Math.round(hz / 2)][1], hit ? mint : coral, 7) +
        label(px(hz), 143, hz + ' Hz', coral));
      show(hit ? 'Matched! The moving peak is the higher tone.' :
        Math.abs(delta) + ' Hz too ' + (delta < 0 ? 'low. Slide right.' : 'high. Slide left.'), hit);
    };
    const slider = range('Your pitch', 330, 330, 660, 1, ' Hz', update);
    drag(slider, scale);
    const hear = (hz: number) => audio.play([sound(1.25, s => s.tone(0, 1.25, hz)), 1]);
    actions.append(button('Hear target', () => hear(target)), button('Hear mine', () => hear(slider.valueAsNumber)),
      button('Hear both', () => audio.play([sound(1.6, s => {
        s.tone(0, 1.6, target, .095);
        s.tone(0, 1.6, slider.valueAsNumber, .095);
      }), 1])));
    update(slider.valueAsNumber);
  }

  function drums(): void {
    const hits = goals.stems[round];
    const removed = new Set<number>();
    goal.textContent = 'Tap all ' + hits.length + ' drum hits to mute them. Look for vertical stripes across the blue notes.';
    board.classList.add('lab-slices');
    const update = () => {
      const win = removed.size === hits.length;
      show(win ? 'Every drum is muted. Listen for the held tone.' :
        removed.size + ' of ' + hits.length + ' muted. Tap a dim stripe to bring it back.', win);
    };
    for (let i = 0; i < 8; i++) {
      const isHit = hits.includes(i);
      const slice = button('', () => {
        if (!isHit) {
          audio.play([sound(.55, s => s.tone(0, .54, 293.66)), 1]);
          if (removed.size !== hits.length) show('That blue line is a held note. Look for a narrow orange burst.');
          return;
        }
        if (removed.has(i)) removed.delete(i);
        else removed.add(i);
        slice.setAttribute('aria-pressed', String(removed.has(i)));
        audio.play([sound(.52, s => s.hit(0, .2)), 1]);
        update();
      });
      slice.setAttribute('aria-label', 'Slice ' + (i + 1) + (isHit ? ', drum hit' : ', held note'));
      if (isHit) {
        slice.className = 'has-hit';
        slice.setAttribute('aria-pressed', 'false');
      }
      const bar = document.createElement('span');
      bar.style.height = 53 + (i * 23 + round * 7) % 39 + '%';
      slice.append(bar);
      board.append(slice);
    }
    actions.append(button('Hear result', () => audio.play([sound(3.6, s => {
      s.tone(0, 3.6, 293.66, .1);
      hits.forEach(i => { if (!removed.has(i)) s.hit(i * .42 + .12); });
    }), 1])), button('Drums only', () => audio.play([sound(3.6, s =>
      hits.forEach(i => s.hit(i * .42 + .12))), 1])));
    update();
  }

  function guitar(): void {
    const strings = ['High E', 'B', 'G'];
    const names = [['E', 'F', 'F♯', 'G'], ['B', 'C', 'C♯', 'D'], ['G', 'G♯', 'A', 'A♯']];
    const [row, fret] = goals.notes[round];
    const target = names[row][fret];
    const hz = (r: number, f: number) => [329.63, 246.94, 196][r] * 2 ** (f / 12);
    const pluck = (r: number, f: number) => audio.play([sound(1.6, s => s.pluck(0, 1.6, hz(r, f))), 1]);
    goal.textContent = 'Play ' + target + ' on the ' + strings[row] + ' string. Tap a fret to hear its note.';
    board.classList.add('lab-guitar');
    const name = (text: string) => {
      const el = document.createElement('span');
      el.textContent = text;
      board.append(el);
    };
    ['', 'Open', '1', '2', '3'].forEach(name);
    strings.forEach((string, r) => {
      name(string);
      names[r].forEach((note, f) => {
        const key = button('', () => {
          pluck(r, f);
          for (const other of board.querySelectorAll('button')) other.setAttribute('aria-pressed', 'false');
          key.setAttribute('aria-pressed', 'true');
          key.textContent = note;
          const hit = r === row && f === fret;
          const direction = r !== row ? 'Try the ' + strings[row] + ' string.' :
            f < fret ? 'Try a fret to the right.' : 'Move one fret left.';
          show(hit ? 'You found ' + target + '! In tab, the number ' + f + ' tells you the fret.' :
            'You played ' + note + '. ' + direction, hit);
        });
        key.setAttribute('aria-label', string + ', ' + (f ? 'fret ' + f : 'open string'));
        key.setAttribute('aria-pressed', 'false');
        board.append(key);
      });
    });
    actions.append(button('Hear ' + target, () => pluck(row, fret)),
      button('Hint', () => show('Use fret ' + fret + ' on the ' + strings[row] + ' string.', solved)));
    show('The top three strings are shown. Open means no finger on the string.');
  }

  function train(): void {
    const [from, target] = goals.training[round];
    const guesses = [from];
    const paint = plot();
    goal.textContent = 'Get within 2 points of ' + target + '% in six tries. Choose how much of the gap to close.';
    const x = (v: number) => 23 + 2.94 * v;
    const y = (v: number) => 120 - 88 * ((v - target) / Math.max(target, 100 - target)) ** 2;
    const paintAt = (value: number) => {
      const curve = Array.from({ length: 101 }, (_, i) => [x(i), y(i)]);
      paint(stroke(curve, violet + '38', 8) + stroke(curve, violet, 2) +
        label(170, 22, 'Guess ' + Number(value.toFixed(1)) + '%', white) +
        stroke([[x(target), 50], [x(target), 123]], blue) +
        label(x(target), 143, 'Target ' + target + '%', blue) +
        guesses.map(v => point(x(v), y(v), coral, 3)).join('') +
        point(x(value), y(value), gold, 8) + point(x(value) - 2, y(value) - 2, white, 2.5));
    };
    const slider = range('Step size', 50, 0, 90, 5, '%', () => {});
    let remaining = 6;
    const advance = button('Train one step', () => {
      cancelAnimationFrame(motion);
      const last = guesses[guesses.length - 1];
      const guess = last + (target - last) * slider.valueAsNumber / 100;
      guesses.push(guess);
      const gap = Math.abs(guess - target);
      remaining--;
      const hit = gap <= 2;
      show(hit ? 'Within 2 points in ' + (6 - remaining) + ' tries. Smaller steps take longer.' :
        remaining ? gap.toFixed(1) + ' points away. ' + remaining + ' tries left.' :
          'Out of tries. Reset and try closing more of the gap.', hit);
      advance.disabled = hit || !remaining;
      audio.play([sound(.35, s => s.hit(0, .14)), 1]);
      const start = performance.now();
      finishMotion = () => paintAt(guess);
      const tick = (now: number) => {
        const t = reduced.matches ? 1 : Math.min(1, Math.max(0, (now - start) / 450));
        paintAt(guess + (last - guess) * (1 - t) ** 3);
        if (t < 1) motion = requestAnimationFrame(tick);
        else finishMotion = undefined;
      };
      tick(start);
    });
    actions.append(advance);
    paintAt(from);
    show('You start at ' + from + '%. Take a step to roll the ball downhill.');
  }

  function align(): void {
    const match = goals.recognition[round];
    const paint = plot();
    const scale = 23;
    const offsets = [[10, -11, 3, -17, 2], [-3, 12, -17, 5, -11], [12, -13, 8, 3, -18]][round];
    goal.textContent = 'Drag the orange clip until all five dots sit directly above their blue partners.';
    const row = (offset: number, y: number) =>
      offsets.map((dy, i) => [21 + i * 39 + offset * scale, y + dy]);
    const update = (shift: number) => {
      const a = row(shift, 51);
      const b = row(match, 117);
      const hit = shift === match;
      let scene = label(12, 18, 'Clip', coral, 'start') + label(328, 146, 'Recording', blue, 'end');
      scene += a.map((p, i) => stroke([p, b[i]], hit ? mint : '#475873', 1.6)).join('');
      for (const [i, points] of [a, b].entries()) {
        const color = i ? blue : coral;
        scene += stroke(points, color + '26', 8) + stroke(points, color, 2.3) +
          points.map(([x, y]) => point(x, y, color) + point(x, y, white, 2)).join('');
      }
      paint(scene);
      show(hit ? 'Match! The clip starts ' + shift + ' seconds into the recording.' :
        'The guides should be vertical. Slide ' + (shift < match ? 'right.' : 'left.'), hit);
    };
    const slider = range('Shift clip', 0, 0, 6, 1, ' s', update);
    drag(slider, scale);
    actions.append(button('Compare timing', () => audio.play([sound(2.2, s => {
      // Compress the displayed seconds into short intervals for a quick comparison.
      for (let i = 0; i < 3; i++) {
        s.hit(slider.valueAsNumber * .14 + i * .46, .2);
        s.tone(match * .14 + i * .46, .13, 483, .14);
      }
    }), 1])));
    update(0);
  }

  function select(id: Topic): void {
    stop();
    topic = id;
    round = rounds.get(id) ?? 0;
    solved = false;
    host.classList.remove('is-solved');
    get('.lab-round').textContent = 'Round ' + (round + 1) + ' / 3';
    get('h4').textContent = titles[id];
    next.hidden = true;
    next.textContent = round === 2 ? 'Play again' : 'Next round →';
    board.className = 'lab-display';
    board.onpointerdown = board.onpointermove = null;
    board.replaceChildren();
    controls.replaceChildren();
    actions.replaceChildren();
    const create = { tour: mixer, frequencies: pitch, stems: drums, notes: guitar, training: train, recognition: align };
    create[id]();
  }
  get('.lab-reset').onclick = () => select(topic);
  next.onclick = () => {
    rounds.set(topic, (round + 1) % 3);
    select(topic);
    (host.querySelector<HTMLElement>('.lab-inputs input, .lab-display button, .lab-actions button'))?.focus({ preventScroll: true });
  };
  function hearTones(frequencies: number[]): void {
    audio.play([sound(1.35, s => {
      for (const hz of frequencies) s.tone(0, 1.35, hz, hz === 220 ? .13 : .085);
    }), 1]);
  }
  return { select, stop, hearTones };
}
