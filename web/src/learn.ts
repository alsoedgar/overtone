import './learn.css';

interface Lesson {
  label: string;
  title: string;
  explanation: string;
  example: string;
  steps: string[];
  results: string[];
  draw: (step: number) => string;
  tool: string;
  view: string;
}

// The drawings use fixed lesson data only. Never insert track metadata as markup.
function label(x: number, y: number, value: string): string {
  return `<text x="${x}" y="${y}" text-anchor="middle">${value}</text>`;
}

function bar(x: number, y: number, w: number, h: number, color = 'mint'): string {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" class="${color}"/>`;
}

function spectrum(step: number): string {
  const low = step === 1 ? 0 : 1;
  const high = step === 0 ? 0 : 0.65;
  const points = Array.from({ length: 361 }, (_, x) => {
    const phase = 8 * Math.PI * x / 360;
    return (x + 30) + ',' + (72 - 21 * (low * Math.sin(phase) + high * Math.sin(2 * phase)));
  });
  return label(210, 24, 'Air pressure over time') +
    `<path d="M30 72H390M30 211H390" class="guide"/>
     <polyline points="${points.join(' ')}" class="wave"/> ` +
    label(210, 137, 'Strength by frequency') +
    bar(117, 211 - 55 * low, 26, 55 * low) +
    bar(277, 211 - 55 * high, 26, 55 * high, 'melon') +
    label(130, 236, '220 Hz') + label(290, 236, '440 Hz');
}

function layers(step: number): string {
  const notes = bar(38, 90, 92, 9) + bar(136, 122, 85, 9) +
    bar(226, 70, 72, 9) + bar(304, 90, 75, 9);
  const hits = [64, 153, 242, 331].map(x => bar(x, 48, 10, 131, 'melon')).join('');
  return label(210, 27, 'High frequencies') + (step !== 2 ? notes : '') +
    (step !== 1 ? hits : '') + label(210, 202, 'Low frequencies') +
    label(210, 235, 'Time →');
}

function prediction(step: number): string {
  const target = 80;
  const guess = target - 60 * 0.5 ** step;
  return label(210, 30, 'How much of this sound is voice?') +
    label(210, 75, 'Known answer · 80%') + bar(40, 88, 340, 23, 'track') +
    bar(40, 88, 3.4 * target, 23) + label(210, 149, 'Model guess · ' + guess + '%') +
    bar(40, 162, 340, 23, 'track') + bar(40, 162, 3.4 * guess, 23, 'melon') +
    label(210, 227, 'Gap · ' + (target - guess) + ' percentage points');
}

function melody(step: number): string {
  const notes = ['C4', 'D4', 'E4', 'G4'];
  const rows = notes.map((note, i) => {
    const y = 181 - i * 40;
    return label(33, y + 5, note) + `<path d="M60 ${y}H390" class="guide"/>`;
  });
  const blocks = [0, 2, 3, 1].map((pitch, i) => {
    const last = step === 2 && i === 3;
    const x = 61 + i * 82;
    return bar(x, 171 - pitch * 40, last ? 80 : 58, 20, last ? 'melon' : 'mint');
  });
  return label(210, 26, step ? 'Notes and lengths' : 'Pitch estimates') + rows.join('') +
    (step ? blocks.join('') : '<path class="wave" d="M61 179l15 3 12-3 32 3M143 102l30-3 28 3M225 62l32-3 26 3M307 143l32-5 26 4"/>') +
    label(210, 231, 'Time →');
}

function fingerprint(step: number): string {
  const offset = step === 2 ? 0 : -94;
  const pattern = (y: number, dx: number) => {
    const points = [[174, 39], [221, 4], [268, 53], [329, 24]];
    return `<g transform="translate(${dx} ${y})">` +
      (step ? '<path class="wave" d="M174 39L221 4 268 53 329 24"/>' : '') +
      points.map(([x, py]) => `<circle cx="${x}" cy="${py}" r="7" class="melon"/>`).join('') + '</g>';
  };
  return label(210, 25, 'Short clip in a busy café') + pattern(42, offset) +
    '<path class="guide" d="M28 124H392"/>' +
    label(210, 150, 'Recording in your library') + pattern(169, 0) +
    [[55, 63], [275, 96], [330, 62], [70, 207], [108, 181], [362, 213]].map(
      ([x, y]) => bar(x, y, 7, 7, 'dust')).join('') +
    (step === 2 ? '<path class="guide" d="M174 81V208M221 46V173M268 95V222M329 66V193"/>' : '');
}

const lessons: Lesson[] = [
  {
    label: 'FFT', title: 'What’s inside a sound?',
    explanation: 'A microphone records one changing wave. A fast Fourier transform (FFT) takes a short slice and measures the strength of different frequencies. Hertz (Hz) means cycles per second.',
    example: 'Tune a guitar. The open A string vibrates about 110 times a second. Look for a peak near 110 Hz and smaller or larger peaks at multiples of that frequency.',
    steps: ['Low A', 'High A', 'Both'],
    results: ['The low tone cycles four times in this slice.', 'The higher tone cycles twice as fast.', 'One wavy line contains both tones. The two bars reveal them separately.'],
    draw: spectrum, tool: 'Open Analyzer', view: 'analysis',
  },
  {
    label: 'Stems', title: 'How do you hear just the drums?',
    explanation: 'Stack many frequency snapshots side by side to make a sound map. A held note draws a long stripe. A drum hit briefly lights up many frequencies at once. Overtone’s HPSS separator uses those shapes to estimate separate layers called stems.',
    example: 'Practice a rhythm by listening to the drums alone. A drum and a guitar can overlap, so you may hear a little guitar leak through.',
    steps: ['Full mix', 'Held notes', 'Drum hits'],
    results: ['Follow the sound map from left to right.', 'The long stripes show notes that last.', 'Each vertical stripe marks a sudden hit.'],
    draw: layers, tool: 'Open Karaoke', view: 'karaoke',
  },
  {
    label: 'Training', title: 'How does a model learn?',
    explanation: 'Start with separate recordings and mix them together. The model guesses how much voice to keep in each part of the sound map. Compare with the original voice, then adjust the model’s internal numbers to reduce mistakes.',
    example: 'To check whether it learned to recognize voices, try a singer it never heard in training. Overtone can use saved models on your song. Training happens separately.',
    steps: ['First guess', 'One update', 'Two updates'],
    results: ['A toy example with one known answer.', 'We moved the guess halfway toward the answer.', 'The gap shrank again. Real training uses many examples and can improve unevenly.'],
    draw: prediction, tool: 'See the pipeline', view: 'pipeline',
  },
  {
    label: 'Notes', title: 'How does a tune become a score?',
    explanation: 'Overtone estimates pitch and listens for the start of each note. It groups those clues into notes with a start time and a length. Higher blocks mean higher pitches. Wider blocks last longer.',
    example: 'Work out a riff by slowing it down and comparing the score with the recording. Edit the length if a note rings longer than the computer guessed.',
    steps: ['Find pitches', 'Make notes', 'Extend D'],
    results: ['The pitch rises twice, then drops.', 'Four blocks spell out C, E, G, D.', 'The final D lasts longer. Its pitch stays the same.'],
    draw: melody, tool: 'Open Score & tab', view: 'score',
  },
  {
    label: 'Recognition', title: 'How can a phone name a song?',
    explanation: 'Imagine a song playing in a noisy café. The original Shazam method picks standout points in the sound map. It pairs them and remembers their frequencies and time gaps. Together these clues form an audio fingerprint.',
    example: 'Overtone’s recognition tool compares a clip with recordings indexed locally. Many matching pairs at the same time offset point to a song. A recording missing from that library cannot be identified this way.',
    steps: ['Find peaks', 'Compare gaps', 'Line up'],
    results: ['Higher dots mean higher frequencies. Gray dots show unrelated sounds.', 'The same pattern appears later in the recording.', 'Shift the clip once and all four marked peaks line up.'],
    draw: fingerprint, tool: 'Inspect frequencies', view: 'analysis',
  },
];

export function setupLearn(host: HTMLElement, showView: (view: string) => void): void {
  let audio: AudioContext | undefined;
  let tone: GainNode | undefined;
  function hear(step: number): void {
    audio ??= new AudioContext();
    const ctx = audio;
    void ctx.resume();
    tone?.disconnect();
    tone = ctx.createGain();
    tone.connect(ctx.destination);
    const now = ctx.currentTime;
    tone.gain.setValueAtTime(0, now);
    tone.gain.linearRampToValueAtTime(.09, now + .025);
    tone.gain.exponentialRampToValueAtTime(.0001, now + 1.2);
    for (const hz of step === 2 ? [220, 440] : [step === 0 ? 220 : 440]) {
      const oscillator = ctx.createOscillator();
      oscillator.frequency.value = hz;
      const level = ctx.createGain();
      level.gain.value = hz === 220 ? 1 : .65;
      oscillator.connect(level).connect(tone);
      oscillator.start(now);
      oscillator.stop(now + 1.25);
    }
  }
  host.classList.add('learn');
  host.innerHTML = `<h2>How Overtone works</h2>
    <div class="learn-index" role="group" aria-label="Topics"></div>
    <article>
      <div class="learn-story">
        <h3></h3><p></p><aside><strong>Try it in real life</strong><p></p></aside>
        <button type="button" class="btn-primary"></button>
      </div>
      <figure>
        <svg aria-hidden="true" viewBox="0 0 420 252"></svg>
        <div class="learn-actions" role="group" aria-label="Illustration steps"></div>
        <button class="hear-tone" type="button" hidden>Hear this example</button>
        <figcaption aria-live="polite"></figcaption>
      </figure>
    </article>`;
  const index = host.querySelector<HTMLElement>('.learn-index')!;
  const actions = host.querySelector<HTMLElement>('.learn-actions')!;
  const chart = host.querySelector('svg')!;
  const listen = host.querySelector<HTMLButtonElement>('.hear-tone')!;
  const open = host.querySelector<HTMLButtonElement>('.btn-primary')!;
  function select(lesson: Lesson, topic: HTMLButtonElement): void {
    for (const button of index.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(button === topic));
    }
    host.querySelector('h3')!.textContent = lesson.title;
    host.querySelector('.learn-story > p')!.textContent = lesson.explanation;
    host.querySelector('aside p')!.textContent = lesson.example;
    open.textContent = lesson.tool + ' →';
    open.onclick = () => showView(lesson.view);
    actions.replaceChildren();
    lesson.steps.forEach((name, i) => {
      const action = document.createElement('button');
      action.type = 'button';
      action.textContent = name;
      action.onclick = () => {
        tone?.disconnect();
        listen.hidden = lesson.draw !== spectrum || typeof AudioContext === 'undefined';
        listen.onclick = () => hear(i);
        for (const button of actions.querySelectorAll('button')) {
          button.setAttribute('aria-pressed', String(button === action));
        }
        chart.innerHTML = `<g class="learn-drawing">${lesson.draw(i)}</g>`;
        host.querySelector('figcaption')!.textContent = lesson.results[i];
      };
      actions.append(action);
    });
    actions.querySelector('button')!.click();
  }
  lessons.forEach((lesson, i) => {
    const topic = document.createElement('button');
    topic.type = 'button';
    topic.textContent = (i + 1) + '. ' + lesson.label;
    topic.onclick = () => select(lesson, topic);
    index.append(topic);
  });
  index.querySelector('button')!.click();
}
