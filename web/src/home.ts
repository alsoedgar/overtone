import catMarkup from './studioCat.svg?raw';

const tools = [
  {
    view: 'analysis', description: 'Spectrum & stems',
    art: `<rect x="6" y="9" width="52" height="43" rx="7" fill="var(--surface)"/>
      <rect x="12" y="15" width="40" height="24" rx="4" fill="#3a2f3a"/>
      <path d="M17 27h6l4-8 6 16 5-11 3 3h6" stroke="#aff0c8" fill="none"/>
      <path d="M15 45h8m19 0h.1m6 0h.1M16 53v3m32-3v3"/>`,
  },
  {
    view: 'keys', description: 'Piano & fretboard',
    art: `<g transform="rotate(-9 32 32)">
      <rect x="5" y="11" width="54" height="43" rx="6" fill="var(--surface)"/>
      <path d="M6 23h52M16 23v30m11-30v30m11-30v30m11-30v30"/>
      <path d="M13 24h6v15h-6zm11 0h6v15h-6zm22 0h6v15h-6z" fill="var(--ink)"/>
      <path d="M12 17h8m25 0h.1m6 0h.1"/></g>`,
  },
  {
    view: 'score', description: 'Sheet music & tabs',
    art: `<g transform="rotate(9 32 32)">
      <rect x="12" y="6" width="40" height="52" rx="5" fill="var(--surface)"/>
      <path d="M20 17h23m-23 7h23m-23 7h23m-23 7h23m-23 7h23" stroke-width="1.6" opacity=".5"/>
      <path d="M28 40V24l14-4v17m-14-9 14-4"/>
      <g fill="var(--ink)"><ellipse cx="24" cy="41" rx="4" ry="3"/><ellipse cx="38" cy="37" rx="4" ry="3"/></g></g>`,
  },
  {
    view: 'captions', description: 'Lyrics & timing',
    art: `<path d="M16 12h32q9 0 9 9v17q0 9-9 9H33L19 56l1-9h-4q-9 0-9-9V21q0-9 9-9Z" fill="var(--surface)"/>
      <path d="M28 25a7 7 0 1 0 0 10m17-10a7 7 0 1 0 0 10" fill="none" stroke-width="4"/>`,
  },
  {
    view: 'karaoke', description: 'Sing & mix',
    art: `<circle cx="40" cy="22" r="15" fill="var(--surface)"/>
      <path d="M25 21 6 52l6 6 29-21ZM30 12l20 20M20 38l3-4" fill="var(--surface)"/>
      <path d="M50 43q1 7 8 8-7 1-8 8-1-7-8-8 7-1 8-8Z" fill="#ffe090"/>`,
  },
  {
    view: 'pipeline', description: 'Signal flow',
    art: `<path d="M32 8v47M12 13v38m40-38v38"/>
      <g fill="var(--surface)"><rect x="5" y="22" width="14" height="12" rx="4"/>
      <rect x="25" y="36" width="14" height="12" rx="4"/><rect x="45" y="15" width="14" height="12" rx="4"/></g>`,
  },
  {
    view: 'learn', description: 'Animated lessons',
    art: `<path d="M5 13q14-6 27 3 13-9 27-3v40q-14-5-27 3-13-8-27-3Z" fill="var(--surface)"/>
      <path d="M32 16v40M12 30h4l3-9 4 18 3-9h1M39 23h12m-12 8h12m-12 8h7"/>`,
  },
];

const TOOL_ARROW_SVG = `<svg class="tool-arrow" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 17 17 7M9 7h8v8"/></svg>`;

function setNightMode(night: boolean): void {
  document.documentElement.classList.toggle('night', night);
  document.getElementById('nightMode')!.setAttribute('aria-pressed', String(night));
  document.querySelector('meta[name="theme-color"]')!.setAttribute('content', night ? '#28232f' : '#fbf5e9');
}

export function greet(): void {
  document.getElementById('greeting')!.textContent = 'Ready when you are';
}

export function setupHome(): void {
  greet();
  try {
    setNightMode(localStorage.getItem('overtone-night') === 'true');
  } catch {
    setNightMode(false);
  }
  document.getElementById('nightMode')!.addEventListener('click', () => {
    const night = !document.documentElement.classList.contains('night');
    setNightMode(night);
    try {
      localStorage.setItem('overtone-night', String(night));
    } catch {
      // Storage can be disabled. Keep the choice for this page.
    }
  });

  // All SVG markup comes from local artwork bundled with the studio.
  const mascot = document.getElementById('mascot')!;
  mascot.innerHTML = catMarkup;
  let petTimer = 0;
  mascot.addEventListener('click', () => {
    clearTimeout(petTimer);
    mascot.classList.add('petted');
    petTimer = window.setTimeout(() => mascot.classList.remove('petted'), 1400);
  });

  const bench = document.getElementById('studioTools')!;
  for (const { view, description, art } of tools) {
    const item = document.createElement('button');
    item.type = 'button';
    item.dataset.view = view;
    const name = document.getElementById('view-' + view)!.textContent!.trim();
    item.innerHTML = `${TOOL_ARROW_SVG}<svg class="tool-art" aria-hidden="true" viewBox="0 0 64 64" fill="none" stroke="var(--ink)"
      stroke-width="3" stroke-linecap="round" stroke-linejoin="round">${art}</svg>
      <strong></strong><small></small>`;
    item.querySelector('strong')!.textContent = name;
    item.querySelector('small')!.textContent = description;
    bench.append(item);
  }
}
