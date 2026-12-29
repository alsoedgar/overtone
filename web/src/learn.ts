import './learn.css';
import { lessons, type Lesson } from './lessons';
import { ease, mix, Stage } from './lessonMotion';
import { setupPlayer } from './lessonPlayer';
import { setupPlayground } from './playground';

const chapterIcons = [
  'M2 12h3l3-7 4 14 4-14 3 7h3',
  'M3 18v-5m4 5V4m5 14v-8m5 8V6m4 12v-4',
  'M3 5h5m5 0h8M3 12h12m5 0h1M3 19h2m5 0h11M8 2v6m7 1v6M5 16v6',
  'M9 17V5l11-2v12M9 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0m11-2a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  'M2 5q12 30 20 0M8 11a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  'M4 16l5-9 6 8 5-10M6 16a2 2 0 1 1-4 0 2 2 0 1 1 4 0m5-9a2 2 0 1 1-4 0 2 2 0 1 1 4 0m6 8a2 2 0 1 1-4 0 2 2 0 1 1 4 0m5-10a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
];

function makeButton(name: string, onClick: () => void): HTMLButtonElement {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = name;
  button.onclick = onClick;
  return button;
}

export function setupLearn(host: HTMLElement, showView: (view: string) => void): void {
  host.classList.add('learn');
  host.innerHTML = `
    <p class="learn-intro">Explore how Overtone works in six short films. Try each experiment without changing your track.</p>
    <div class="learn-index" role="group" aria-label="Lessons"></div>
    <article>
      <div class="learn-story">
        <small></small>
        <h3></h3>
        <p class="learn-purpose"></p>
      </div>
      <div class="learn-player">
        <figure></figure>
        <aside class="learn-side" aria-label="Interactive examples">
          <div class="learn-modes" role="group" aria-label="Activity mode">
            <button type="button">Challenge</button>
            <button type="button">Free play</button>
          </div>
          <div class="learn-challenge"></div>
          <div class="learn-lab" hidden>
            <h4></h4>
            <canvas width="640" height="384" aria-hidden="true"></canvas>
            <div class="learn-setting">
              <label for="learnValue"></label>
              <output for="learnValue"></output>
            </div>
            <input type="range" id="learnValue" aria-describedby="learnHint">
            <div class="learn-examples" role="group" aria-label="Example settings"></div>
            <p id="learnHint"></p>
            <div class="lab-actions" role="group" aria-label="Preview tones" hidden></div>
          </div>
        </aside>
      </div>
      <div class="learn-check" role="group" aria-labelledby="learnQuestion">
        <strong id="learnQuestion"></strong>
        <div></div>
        <p aria-live="polite"></p>
      </div>
      <div class="learn-details">
        <div><h4>How I built it</h4><p></p></div>
        <div><h4>Why it helps</h4><p></p></div>
        <div><h4>What to watch for</h4><p></p></div>
      </div>
      <div class="learn-footer">
        <button type="button" class="learn-open"></button>
        <button type="button" class="learn-next btn-primary"></button>
      </div>
    </article>
    <section class="learn-bench" aria-labelledby="learnBenchTitle">
      <h3 id="learnBenchTitle">Speed or cleaner backing tracks?</h3>
      <p>I compared three ways of removing vocals. Each processed the same 16 clips
        from the MUSDB18-HQ collection. See how closely each result matched
        the original backing track and how long it took.</p>
      <div role="group" aria-label="Benchmark metric"></div>
      <ul></ul>
      <p aria-live="polite"></p>
      <small>Overtone v6 results · 15 seconds per clip · RTX 5080 test system</small>
    </section>`;

  const get = <T extends HTMLElement = HTMLElement>(selector: string) => host.querySelector<T>(selector)!;
  const index = get('.learn-index');
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const player = setupPlayer(get('figure'), reduced);
  const challenge = get('.learn-challenge');
  const lab = get('.learn-lab');
  const game = setupPlayground(challenge, reduced);
  const explorer = setupExplorer(lab, reduced, game.hearTones);
  const modes = get('.learn-modes');
  const open = get<HTMLButtonElement>('.learn-open');
  const next = get<HTMLButtonElement>('.learn-next');

  function mode(free: boolean): void {
    challenge.hidden = free;
    lab.hidden = !free;
    game.stop();
    modes.children[0].setAttribute('aria-pressed', String(!free));
    modes.children[1].setAttribute('aria-pressed', String(free));
  }
  modes.children[0].addEventListener('click', () => mode(false));
  modes.children[1].addEventListener('click', () => mode(true));
  function visibility(): void {
    const visible = !host.hidden && !document.hidden;
    player.visible(visible);
    if (!visible) game.stop();
  }
  document.addEventListener('visibilitychange', visibility);
  new MutationObserver(visibility).observe(host, { attributeFilter: ['hidden'] });

  function select(i: number): void {
    const lesson = lessons[i];
    player.select(lesson);
    game.select(lesson.id);
    explorer(lesson);
    mode(false);
    Array.from(index.children).forEach((button, j) => {
      button.setAttribute('aria-pressed', String(i === j));
    });
    get('.learn-story small').textContent = 'Lesson ' + (i + 1) + ' of ' + lessons.length;
    get('.learn-story h3').textContent = lesson.title;
    get('.learn-purpose').textContent = lesson.purpose;
    const details = [lesson.build, lesson.strength, lesson.limit];
    host.querySelectorAll('.learn-details p').forEach((p, j) => p.textContent = details[j]);
    open.textContent = lesson.tool + ' ↗';
    open.onclick = () => showView(lesson.view);
    const nextIndex = (i + 1) % lessons.length;
    next.textContent = lessons[nextIndex].name + ' →';
    next.onclick = () => {
      select(nextIndex);
      (index.children[nextIndex] as HTMLButtonElement).focus({ preventScroll: true });
      host.scrollIntoView({ block: 'start' });
    };
    get('#learnQuestion').textContent = lesson.question;
    const feedback = get('.learn-check p');
    const answers = get('.learn-check div');
    feedback.textContent = '';
    answers.replaceChildren(...lesson.choices.map((choice, j) => {
      const answer = makeButton(choice, () => {
        for (const item of answers.children) item.setAttribute('aria-pressed', String(item === answer));
        feedback.textContent = (lesson.answer === j ? 'Correct. ' : 'Try again. ') + lesson.why;
      });
      answer.setAttribute('aria-pressed', 'false');
      return answer;
    }));
  }

  lessons.forEach((item, i) => {
    const button = makeButton(item.name, () => select(i));
    const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    icon.setAttribute('viewBox', '0 0 24 24');
    icon.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS(icon.namespaceURI, 'path');
    path.setAttribute('d', chapterIcons[i]);
    icon.append(path);
    button.prepend(icon);
    index.append(button);
  });
  select(0);
  visibility();
  setupComparison(get('.learn-bench'));
}

// v6, MUSDB18-HQ, from ml/benchmarks/README.md. RTF is elapsed / audio duration.
function setupComparison(host: HTMLElement): void {
  const models = ['HPSS', 'U-Net v6', 'HTDemucs 6-stem'];
  const metrics = [
    {
      name: 'Vocal removal', values: [9.83, 9.37, 25.24], unit: ' dB',
      caption: 'Higher is better. HTDemucs came closest to the backing track without vocals. The score compares the desired sound to the error left over, in decibels (dB).',
    },
    {
      name: 'Processing time', values: [.017, .031, .183].map(ratio => ratio * 15), unit: ' s',
      caption: 'Lower is faster. HPSS took the least time. These estimates use the reported processing rates for a 15-second clip. Your hardware and settings affect timing.',
    },
  ];
  const buttons = host.querySelector('div')!;
  const list = host.querySelector('ul')!;
  metrics.forEach((metric, i) => {
    const button = makeButton(metric.name, () => {
      Array.from(buttons.children).forEach((item, j) => item.setAttribute('aria-pressed', String(i === j)));
      list.replaceChildren(...models.map((model, j) => {
        const item = document.createElement('li');
        const bar = document.createElement('meter');
        bar.setAttribute('aria-label', model + ' ' + metric.name);
        bar.setAttribute('aria-valuetext', metric.values[j].toFixed(2) + metric.unit);
        bar.max = Math.max(...metric.values);
        bar.value = metric.values[j];
        item.append(model, bar, metric.values[j].toFixed(2) + metric.unit);
        return item;
      }));
      host.querySelector('p[aria-live]')!.textContent = metric.caption;
    });
    buttons.append(button);
  });
  buttons.querySelector('button')!.click();
}

// Free play keeps the original adjustable diagrams available beside the
// film. Each diagram stays on the part affected by its slider.
function setupExplorer(host: HTMLElement, reduced: MediaQueryList, hear: (tones: number[]) => void) {
  const canvas = host.querySelector('canvas')!;
  const stage = new Stage(canvas.getContext('2d')!);
  const slider = host.querySelector('input')!;
  const presets = host.querySelector<HTMLElement>('.learn-examples')!;
  const output = host.querySelector('output')!;
  const listen = host.querySelector<HTMLElement>('.lab-actions')!;
  listen.append(makeButton('Hear low', () => hear([220])),
    makeButton('Hear high', () => hear([slider.valueAsNumber])),
    makeButton('Hear both', () => hear([220, slider.valueAsNumber])));
  let lesson: Lesson;
  let tween = 0;
  let start = 0;
  let origin = 0;

  function draw(value: number): void {
    stage.clear();
    lesson.draw(stage, lesson.previewTime, value);
  }

  function update(from = slider.valueAsNumber): void {
    cancelAnimationFrame(tween);
    const value = slider.valueAsNumber;
    const description = value + lesson.unit;
    output.value = description;
    slider.setAttribute('aria-valuetext', description);
    host.querySelector('#learnHint')!.textContent = lesson.hint(value);
    Array.from(presets.children).forEach((button, i) => {
      button.setAttribute('aria-pressed', String(value === lesson.examples[i][1]));
    });
    const begin = performance.now();
    const tick = (now: number) => {
      const t = from === value || reduced.matches ? 1 : ease(now - begin, 0, 450);
      draw(mix(from, value, t));
      if (t < 1) tween = requestAnimationFrame(tick);
    };
    tick(begin);
  }
  slider.oninput = () => update();
  canvas.onpointerdown = event => {
    if (!lesson.drag || !event.isPrimary || event.button !== 0) return;
    start = slider.valueAsNumber;
    origin = event.clientX;
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointermove = event => {
    if (!lesson.drag || !canvas.hasPointerCapture(event.pointerId)) return;
    const scale = lesson.drag.pixelsPerUnit * canvas.getBoundingClientRect().width / 640;
    slider.valueAsNumber = Math.round(start + (event.clientX - origin) / scale);
    update();
  };
  new ResizeObserver(([entry]) => {
    if (entry.contentRect.width > 0) {
      stage.resize(entry.contentRect.width);
      draw(slider.valueAsNumber);
    }
  }).observe(canvas);

  return (item: Lesson) => {
    lesson = item;
    host.querySelector('h4')!.textContent = item.steps[Math.floor(item.previewTime)][0];
    listen.hidden = item.id !== 'frequencies' || typeof AudioContext === 'undefined';
    canvas.classList.toggle('can-drag', !!item.drag);
    host.querySelector('label')!.textContent = item.control;
    slider.min = String(item.min);
    slider.max = String(item.max);
    slider.value = String(item.initial);
    presets.replaceChildren(...item.examples.map(([name, value]) => makeButton(name, () => {
      const from = slider.valueAsNumber;
      slider.value = String(value);
      update(from);
    })));
    update();
  };
}
