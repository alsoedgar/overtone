const tools = [
  ['analysis', 'Spectrum and stems'],
  ['keys', 'Piano and fretboard'],
  ['score', 'Sheet music and tabs'],
  ['captions', 'Lyrics and timing'],
  ['karaoke', 'Sing and mix'],
  ['pipeline', 'Trace the signal'],
  ['learn', 'Watch the lessons'],
];

const toolArrow = `<svg class="tool-arrow" width="18" height="18" viewBox="0 0 24 24"
  fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"
  stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6"/></svg>`;

function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

function setNightMode(night: boolean): void {
  document.documentElement.classList.toggle('night', night);
  byId('nightMode').setAttribute('aria-pressed', String(night));
  byId('nightMode').title = night ? 'Switch to light theme' : 'Switch to dark theme';
  document.querySelector('meta[name="theme-color"]')!.setAttribute('content', night ? '#121214' : '#f6f6f7');
}

export function showLinkPanel(open: boolean): void {
  byId('linkPanel').hidden = !open;
  byId('showLink').setAttribute('aria-expanded', String(open));
  if (open) byId('urlInput').focus();
}

function setupMenu(): void {
  const toggle = byId('openMenu');
  const nav = byId('studioNav');
  const isOpen = () => toggle.getAttribute('aria-expanded') === 'true';
  const close = () => toggle.setAttribute('aria-expanded', 'false');
  toggle.onclick = () => {
    toggle.setAttribute('aria-expanded', String(!isOpen()));
    if (isOpen()) nav.querySelector<HTMLButtonElement>('[aria-pressed="true"]')?.focus();
  };
  document.addEventListener('click', (event) => {
    if (!isOpen() || toggle.contains(event.target as Node)) return;
    if (nav.contains(event.target as Node)) toggle.focus();
    close();
  });
  document.addEventListener('focusin', (event) => {
    if (!nav.contains(event.target as Node) && event.target !== toggle) close();
  });
  document.addEventListener('keydown', (event) => {
    if (isOpen() && event.key === 'Escape') {
      event.stopPropagation();
      close();
      toggle.focus();
    }
  });
}

// Use the existing buttons as the source of truth so adding, renaming and
// removing tracks always updates search, including saved Spotify references.
function setupSearch(): void {
  const dialog = byId<HTMLDialogElement>('searchDialog');
  const field = byId<HTMLInputElement>('searchInput');
  const results = byId('searchResults');
  const trigger = byId('openSearch');
  if (/Mac|iPhone|iPad/.test(navigator.platform)) trigger.querySelector('kbd')!.textContent = '⌘ K';

  let tracksOnly = false;

  function filter(): void {
    const query = field.value.toLocaleLowerCase().trim();
    results.replaceChildren();
    const add = (target: HTMLElement, name: string, group: string, extra = '') => {
      if (!(name + ' ' + extra).toLocaleLowerCase().includes(query)) return;
      const row = document.createElement('button');
      row.type = 'button';
      const label = document.createElement('span');
      label.textContent = name;
      const kind = document.createElement('small');
      kind.textContent = group;
      const icon = target.querySelector('svg') ?? byId('view-library').querySelector('svg')!;
      row.append(icon.cloneNode(true), label, kind);
      row.onclick = () => {
        dialog.close();
        target.click();
      };
      results.append(row);
    };
    for (const [id, description] of tracksOnly ? [] : tools) {
      const target = byId('view-' + id);
      add(target, target.textContent!.trim(), 'Studio', description);
    }
    document.querySelectorAll<HTMLElement>('.track-chip-main').forEach((target) => {
      add(target, target.querySelector('.track-chip-title')!.textContent!, 'Track', target.title);
    });
    document.querySelectorAll<HTMLElement>('.spotify-reopen').forEach((target) => {
      add(target, target.textContent!, 'Spotify', target.title);
    });
    if (!results.childElementCount) {
      const empty = document.createElement('p');
      empty.textContent = tracksOnly ? 'No matching tracks or saved links.' : 'No matching tools, tracks or saved links.';
      results.append(empty);
    }
  }

  function open(library: boolean): void {
    tracksOnly = library;
    const label = library ? 'Search tracks and saved links' : 'Search tracks and tools';
    dialog.setAttribute('aria-label', label);
    field.setAttribute('aria-label', label);
    field.placeholder = label;
    field.value = '';
    filter();
    dialog.showModal();
    field.focus();
  }
  trigger.onclick = () => open(false);
  byId('searchLibrary').onclick = () => open(true);
  field.oninput = filter;
  dialog.querySelector<HTMLButtonElement>('[data-close]')!.onclick = () => dialog.close();
  dialog.onclick = (event) => {
    if (event.target === dialog) dialog.close();
  };
  dialog.onkeydown = (event) => {
    event.stopPropagation();
    if (event.key === 'Escape') {
      event.preventDefault();
      dialog.close();
    }
    if (event.key === 'Enter' && event.target === field) {
      event.preventDefault();
      results.querySelector('button')?.click();
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    event.preventDefault();
    const rows = [field, ...results.querySelectorAll('button')];
    const index = rows.indexOf(document.activeElement as HTMLButtonElement);
    rows[(index + rows.length + (event.key === 'ArrowDown' ? 1 : -1)) % rows.length].focus();
  };
  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      if (!document.querySelector('dialog[open]')) trigger.click();
    }
  });
}

export function setupHome(): void {
  setNightMode(document.documentElement.classList.contains('night'));
  byId('nightMode').onclick = () => {
    const night = !document.documentElement.classList.contains('night');
    setNightMode(night);
    try {
      localStorage.setItem('overtone-night', String(night));
    } catch {
      // Storage can be disabled. Keep the choice for this page.
    }
  };
  byId('showLink').onclick = () => showLinkPanel(byId('linkPanel').hidden);
  setupMenu();
  setupSearch();
  const bench = byId('studioTools');
  for (const [view, description] of tools) {
    const nav = byId('view-' + view);
    const item = document.createElement('button');
    item.type = 'button';
    item.dataset.view = view;
    item.innerHTML = `<span class="tool-art" aria-hidden="true"></span>
      <strong></strong><small></small>${toolArrow}`;
    item.querySelector('strong')!.textContent = nav.textContent!.trim();
    item.querySelector('small')!.textContent = description;
    item.querySelector('.tool-art')!.append(nav.querySelector('svg')!.cloneNode(true));
    bench.append(item);
  }
  byId('studioNav').querySelectorAll('button').forEach((button) => {
    const name = button.textContent!.trim();
    button.title ||= name;
    if (!button.hasAttribute('aria-label')) button.setAttribute('aria-label', name);
  });
}
