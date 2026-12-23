import { spotifyShareUrl } from './api';
import './spotifyLibrary.css';

interface Bookmark {
  url: string;
  title: string;
  custom?: boolean;
}

const storageKey = 'overtone.spotifyLinks.v1';
const titleLimit = 100;

function label(item: Bookmark): string {
  if (item.title) return item.title;
  const [, type, id] = new URL(item.url).pathname.split('/');
  return type[0].toUpperCase() + type.slice(1) + ' · ' + id.slice(-8);
}

function button(text: string, action: () => void): HTMLButtonElement {
  const control = document.createElement('button');
  control.type = 'button';
  control.textContent = text;
  control.onclick = action;
  return control;
}

export function setupSpotifyLibrary(
  host: HTMLElement,
  open: (url: string) => void,
  remove: (url: string) => void,
) {
  host.classList.add('spotify-library');
  const heading = document.createElement('h3');
  heading.textContent = 'Spotify links';
  heading.tabIndex = -1;
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  const list = document.createElement('ul');
  host.replaceChildren(heading, status, list);

  let items: Bookmark[] = [];
  let temporary = false;
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(storageKey) ?? '[]');
    if (Array.isArray(stored)) {
      for (const entry of stored) {
        if (typeof entry?.url !== 'string' || typeof entry.title !== 'string') continue;
        const url = spotifyShareUrl(entry.url);
        if (!url) continue;
        items.push({ url, title: entry.title.slice(0, titleLimit), custom: !!entry.custom });
      }
    }
  } catch {
    temporary = true;
  }

  function commit(): void {
    try {
      localStorage.setItem(storageKey, JSON.stringify(items));
      temporary = false;
    } catch {
      temporary = true;
    }
    render();
  }

  function focusRow(index: number): void {
    const row = list.children[Math.min(index, items.length - 1)];
    (row?.querySelector('button') ?? heading).focus();
  }

  function rename(row: HTMLElement, item: Bookmark, index: number): void {
    const form = document.createElement('form');
    const input = document.createElement('input');
    input.type = 'text';
    input.maxLength = titleLimit;
    input.required = true;
    input.pattern = '.*\\S.*';
    input.value = label(item);
    input.setAttribute('aria-label', 'New name for ' + label(item));
    const submit = document.createElement('button');
    submit.type = 'submit';
    submit.textContent = 'Save';
    const cancel = () => {
      render();
      focusRow(index);
    };
    form.append(input, submit, button('Cancel', cancel));
    form.onsubmit = (event) => {
      event.preventDefault();
      item.title = input.value.trim();
      item.custom = true;
      commit();
      focusRow(index);
    };
    form.onkeydown = (event) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        cancel();
      }
    };
    row.replaceChildren(form);
    input.select();
  }

  function render(): void {
    status.textContent = temporary
      ? 'Browser storage unavailable. Changes last until you reload.'
      : items.length ? 'Saved in this browser. Select a link to reopen the player.'
        : 'Open a Spotify link to save it in this browser.';
    list.replaceChildren();
    items.forEach((item, index) => {
      const row = document.createElement('li');
      const title = label(item);
      const play = button(title, () => open(item.url));
      play.className = 'spotify-reopen';
      play.title = item.url;
      play.setAttribute('aria-label', 'Open ' + title);
      const edit = button('Rename', () => rename(row, item, index));
      edit.setAttribute('aria-label', 'Rename ' + title);
      const forget = button('Remove', () => {
        if (!window.confirm('Remove “' + title + '” and any matching audio saved in this browser?')) return;
        items.splice(index, 1);
        commit();
        remove(item.url);
        focusRow(index);
      });
      forget.className = 'btn-ghost btn-danger';
      forget.setAttribute('aria-label', 'Remove ' + title + ' from saved links');
      row.append(play, edit, forget);
      list.append(row);
    });
  }

  render();
  return {
    save(raw: string, title?: string): void {
      const url = spotifyShareUrl(raw);
      if (!url) return;
      const item: Bookmark = items.find((entry) => entry.url === url) ?? { url, title: '' };
      if (!item.custom && title?.trim()) item.title = title.trim().slice(0, titleLimit);
      items = [item, ...items.filter((entry) => entry.url !== url)];
      commit();
    },
  };
}
