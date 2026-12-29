import { blue, coral, ease, gold, grid, ink, linear, mint, mix, muted, Stage, tau, violet, white } from './lessonMotion';
import type { Lesson } from './lessons';

// Each shot has a local clock. All positions, including particle trails, can
// be reconstructed on a seek without stepping through any earlier frames.
type Shot = (s: Stage, t: number) => void;
const sin = (cycles: number) => Math.sin(tau * cycles);
const cos = (cycles: number) => Math.cos(tau * cycles);
const pulse = (t: number) => t < 0 ? 0 : Math.exp(-t * 3);
const bell = (x: number) => Math.exp(-x * x);
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function spark(s: Stage, x: number, y: number, c: string, r = 5) {
  s.halo(x, y, r * 5, c);
  s.dot(x, y, c, r);
  s.dot(x, y, white, r * .42);
}

function cursor(s: Stage, x: number, a = 85, b = 300) {
  s.line(x, a, x, b, gold, 1.3);
  s.dot(x, a, gold, 3);
}

function ribbon(s: Stage, x: number, y: number, w: number, fn: (u: number) => number,
                color: string, progress = 1, stroke = 2.6) {
  s.curve(x, y, w, fn, color + '22', progress, stroke * 3);
  s.curve(x, y, w, fn, color, progress, stroke);
  spark(s, x + w * progress, y - fn(progress), color, 3.5);
}

const tour: Shot[] = [
  (s, t) => {
    const split = ease(t, 4.7, 8);
    const d = t * .19;
    const voice = (u: number) => 31 * sin(6 * u - d) + 10 * sin(12 * u - 2 * d);
    const drum = (u: number) => 59 * sin(52 * (u - d)) * Math.exp(-17 * ((u + 10 - d) % .25));
    for (const i of range(2)) {
      const y = 195 + (i ? 76 : -76) * split;
      const c = i ? coral : blue;
      s.line(54, y, 586, y);
      const fn = (u: number) => mix(voice(u) + drum(u), i ? drum(u) : voice(u), split);
      ribbon(s, 54, y, 532, fn, split < .01 ? white : c);
      s.layer(split, () => s.text(54, y - 55, i ? 'Drums' : 'Voice', c, 20, 'left'));
    }
    s.layer(1 - split, () => {
      for (const i of range(38)) {
        const u = (i / 38 + d) % 1;
        s.dot(54 + 532 * u, 195 - voice(u) - drum(u), i % 2 ? coral : blue, 3);
      }
    });
    s.text(320, 347, split < .5 ? 'One recording' : 'Two estimated tracks', white, 22);
  },
  (s, t) => {
    const gain = 1 - ease(t, 6, 8);
    const x = 70 + 45 * t;
    const hit = (u: number) => {
      const a = (u * 12 - 1.95 + 22.2) % 2.22;
      return 60 * Math.exp(-5 * a) * sin(13 * a);
    };
    const voice = (u: number) => gain * (30 * sin(12 * u) + 12 * sin(24 * u));
    for (const i of range(2)) {
      const fn = i ? hit : voice;
      const y = i ? 265 : 127;
      const c = i ? coral : blue;
      s.line(70, y, 610, y);
      s.curve(70, y, 540, fn, c + '55');
      ribbon(s, 70, y, 540, fn, c, t / 12);
      spark(s, 35, y, c, 4 + Math.abs(fn(t / 12)) / 5);
    }
    cursor(s, x, 77, 318);
    s.text(320, 350, 'Voice volume   ' + Math.round(gain * 100) + '%', blue);
  },
  (s, t) => {
    const morph = ease(t, 5.4, 7.2);
    for (const i of range(3)) {
      const y = 269 - 69 * i;
      const x = 68 + i * 177;
      const at = t - (t < 6 ? .7 + 2.04 * i : 7 + 1.72 * i);
      const c = [blue, mint, violet][i];
      const grow = linear(at, 0, 1.42);
      s.line(45, y, 594, y, grid, 1, true);
      s.layer(.22 + .78 * ease(at, -.2, .1), () => {
        const fn = (u: number) => 21 * (1 - morph) * sin([4, 5, 6][i] * u - t * .45);
        s.curve(x, y, 140, fn, c, 1, 2 + morph * 16);
        s.text(x + 70, y - 37, ['C', 'E', 'G'][i], c, 28);
        if (at >= 0 && at < 1.6) spark(s, x + 140 * grow, y - fn(grow), gold, 8);
      });
    }
    s.text(320, 346, morph < .5 ? 'Faster vibration → higher pitch' : 'One block per note', white);
  },
  (s, t) => {
    const a = ease(t, .4, 3.7);
    for (const i of range(5)) s.line(55, 130 + i * 25, 55 + 530 * a, 130 + i * 25, muted);
    s.layer(a, () => s.line(114, 255, 176, 255, muted));
    for (const i of range(3)) {
      const x = 145 + 175 * i;
      const y = mix(269 - 69 * i, 255 - 25 * i, a);
      const dt = t - 4.37 - 2.4 * i;
      const c = dt >= 0 && dt < 2.05 ? gold : [blue, mint, violet][i];
      const w = mix(63, 2, a);
      s.line(x - w, y, x + w, y, c, 19);
      s.line(x + 9, y, x + 9, y - 73 * a, c, 3);
      s.text(x, 309, ['C', 'E', 'G'][i], c, 26);
      if (dt >= 0) s.layer(pulse(dt), () => s.arc(x, y, 13 + dt * 74, gold));
    }
    const pos = 145 + 175 * (t - 4.37) / 2.4;
    if (pos > 44 && pos < 590) cursor(s, pos, 83, 277);
    s.layer(a, () => s.text(320, 352, 'Sing when the gold line reaches a note', gold, 18));
  },
];

export function drawFilm(s: Stage, lesson: Lesson, seconds: number) {
  const shots = movies[lesson.id];
  const index = Math.min(3, Math.floor(seconds / 12));
  const t = seconds - index * 12;
  const change = index === 3 ? 0 : ease(t, 11.58, 12);
  s.layer(1 - change, () => {
    s.text(320, 35, lesson.steps[index][0], white, 31);
    shots[index](s, t);
  });
  s.layer(change, () => {
    s.text(320, 35, lesson.steps[index + 1][0], white, 31);
    shots[index + 1](s, 0);
  });
}

const frequencies: Shot[] = [
  (s, t) => {
    for (const i of range(2)) {
      const y = i ? 261 : 126;
      const color = i ? coral : blue;
      const cycles = 2 * (i + 1);
      const phase = t * cycles / 5;
      const x = 105 + 45 * cos(phase);
      const h = y - 45 * sin(phase);
      s.arc(105, y, 45, grid);
      s.arc(105, y, 45, color, 3, -phase * tau, 1.5);
      s.line(105, y, x, h, color, 2);
      s.line(x, h, 200, h, muted, 1, true);
      s.line(200, y, 585, y);
      s.curve(200, y, 385, u => 45 * sin(phase - u * cycles), color);
      spark(s, x, h, color);
      spark(s, 200, h, color);
      s.text(390, y - 58, (220 * (i + 1)) + ' Hz', color, 20);
    }
    s.text(320, 350, 'Slowed down   ·   twice as many turns', white, 19);
  },
  (s, t) => {
    const a = ease(t, 3.5, 6.8);
    const f = (u: number) => 44 * sin(3 * u - t * .28);
    const g = (u: number) => 27 * sin(6 * u - t * .56);
    const x = (t * .118) % 1;
    for (const i of range(2)) {
      const y = mix(i ? 277 : 126, 200, a);
      const c = i ? coral : blue;
      const fn = (u: number) => (i ? g : f)(u) + a * (i ? f : g)(u);
      s.line(67, y, 573, y);
      ribbon(s, 67, y, 506, fn, c);
      spark(s, 67 + x * 506, y - fn(x), c, 7);
    }
    s.layer(a, () => {
      ribbon(s, 67, 200, 506, u => f(u) + g(u), white);
      const at = 67 + x * 506;
      s.line(at, 200, at, 200 - f(x), blue, 6);
      s.line(at, 200 - f(x), at, 200 - f(x) - g(x), coral, 6);
      spark(s, at, 200 - f(x) - g(x), white);
    });
    s.text(320, 345, a < .5 ? 'Add the heights at each instant' : 'Which two tones are inside?', white);
  },
  (s, t) => {
    // Wind a 4/220 second sample. Its centroid is a Fourier coefficient.
    const hz = 165 + 55 * ease(t, 4.8, 8.88);
    const point = (u: number) => {
      const r = 71 + 35 * cos(4 * u) + 18 * cos(8 * u);
      const angle = 4 * u * hz / 220;
      return [180 + r * cos(angle), 198 - r * sin(angle)];
    };
    const pts = range(601).map(i => point(i / 600));
    for (const r of [36, 71, 106]) s.arc(180, 198, r, grid, 1);
    s.polyline(pts, blue + '80', 1.7);
    for (const i of range(4)) {
      const u = (t / 5 + i / 4) % 1;
      const [x, y] = point(u);
      spark(s, x, y, i ? mint : white);
      s.polyline(pts.slice(Math.max(0, Math.floor(600 * u) - 26), Math.floor(600 * u) + 1), white, 2);
    }
    const dx = pts.slice(0, 600).reduce((v, p) => v + p[0] - 180, 0) / 600;
    const dy = pts.slice(0, 600).reduce((v, p) => v + p[1] - 198, 0) / 600;
    const strength = Math.hypot(dx, dy);
    s.line(180, 198, 180 + dx, 198 + dy, gold, 4);
    spark(s, 180 + dx, 198 + dy, gold);
    s.text(463, 126, Math.round(hz) + ' Hz', white, 38);
    s.text(463, 168, 'Test frequency', muted, 18);
    s.line(372, 222, 554, 222, grid, 5);
    if (strength > .8) s.arrow(372, 222, 372 + strength * 10, 222, gold);
    spark(s, 372 + strength * 10, 222, gold);
    s.text(463, 264, 'Match strength', gold, 19);
    s.text(320, 349, hz < 219 ? 'The pushes cancel out' : 'The pushes line up', white);
  },
  (s, t) => {
    const high = 440 + 220 * ease(t, 6.5, 9.5);
    const x = (hz: number) => 58 + hz * .7;
    s.line(58, 284, 585, 284, muted);
    for (const i of range(7)) {
      const at = x(110 * i);
      s.line(at, 284, at, 291, muted);
      s.text(at, 310, String(i * 110), muted, 16);
    }
    const sweep = linear(t, .3, 6.2);
    for (const [i, hz] of [220, high].entries()) {
      const c = i ? coral : blue;
      const h = i ? 119 : 162;
      const height = (u: number) => h * bell((u * 750 - hz) / 20);
      s.curve(58, 284, 525, height, c, sweep, 3);
      s.layer(ease(sweep * 750 - hz, -12, 14), () => {
        spark(s, x(hz), 284 - h, c, 6 + sin(t * 1.1));
        s.text(x(hz), 253 - h, Math.round(hz) + ' Hz', c);
      });
    }
    if (sweep < 1) cursor(s, 58 + sweep * 525, 77, 285);
    else s.curve(113, 349, 414, u => 11 * sin(5 * u - t) + 7 * sin((5 * u - t) * high / 220), white, 1, 2);
  },
];

const stems: Shot[] = [
  (s, t) => {
    // Tilt the same time-frequency surface from a landscape into a flat map.
    const top = ease(t, 3.8, 8.6);
    const sweep = t / 12;
    for (let j = 32; j >= 0; j--) {
      const v = j / 32;
      const height = (u: number) => .79 * bell((v - .38) * 15)
        + .43 * bell((v - .72) * 16) + .72 * bell(18 * sin(u - .25));
      const coords = (u: number) => [
        82 + 476 * u + (1 - top) * ((v - .5) * 93 - u * 33),
        mix(296 - v * 103 - u * 42 - height(u) * 89, 303 - v * 210, top),
      ];
      s.polyline(range(126).map(i => coords(i / 125)), grid, 1);
      for (const i of range(86)) {
        const u = i / 86;
        const h = height(u);
        const [x, y] = coords(u);
        const c = Math.abs(sin(u - .25)) < .08 ? coral : blue;
        s.layer(.12 + h * (.58 + .26 * sin(u - t * .3)) + .4 * bell((u - sweep) * 32),
          () => s.dot(x, y, c, 1 + h * 2));
      }
    }
    s.layer(top, () => {
      s.arrow(81, 326, 558, 326, muted);
      s.text(320, 352, 'Time', white, 19);
      s.arrow(56, 303, 56, 94, muted);
      s.text(81, 72, 'Pitch', white, 18);
    });
  },
  (s, t) => {
    const scan = linear(t, .15, 11.6);
    for (const i of range(15)) s.line(75, 88 + 14 * i, 567, 88 + 14 * i, grid, 1);
    for (const [i, y] of [228, 144].entries()) {
      const x = 75 + scan * 492;
      s.layer(i ? .48 : 1, () => {
        s.line(75, y, x, y, blue + '33', 17);
        s.line(75, y, x, y, blue, 4);
        spark(s, x, y, blue, 7 + 2 * sin(t));
        s.curve(75, y, 492, u => 13 * sin(12 * (i + 1) * u - t), white, scan, 1.6);
      });
    }
    cursor(s, 75 + scan * 492, 83, 289);
    s.text(320, 332, 'Same pitch, moment after moment', blue);
  },
  (s, t) => {
    for (const y of [144, 228]) s.line(74, y, 565, y, blue, 4);
    for (const [i, time] of [.8, 3.21, 5.65, 8.08].entries()) {
      const x = 126 + i * 128;
      const dt = t - time;
      s.layer(ease(dt, -.1, .18), () => {
        for (const j of range(32)) {
          const y = 86 + j * 6.7;
          const w = 4 + 17 * pulse(dt) + 2 * sin(j * .35 - t);
          s.line(x - w, y, x + w, y, coral, 3);
        }
        for (const y of [144, 228]) spark(s, x, y, gold, 4 + 9 * pulse(dt));
      });
    }
    const zoom = ease(t, 8.3, 9.9);
    s.layer(zoom, () => {
      s.dot(382, 228,  ink, 66 * zoom);
      s.arc(382, 228, 66 * zoom, gold);
      s.arc(382, 228, 40 * zoom, blue, 11, 0, tau * .65);
      s.arc(382, 228, 40 * zoom, coral, 11, tau * .65, tau * .35);
      s.text(382, 228, 'Both', white, 19);
    });
    s.text(320, 344, t < 6 ? 'Many pitches at once' : 'One spot can contain two sounds', white);
  },
  (s, t) => {
    const a = ease(t, 0, 3.1);
    const gain = 1 - ease(t, 7, 9.5);
    const wave = (u: number) => 29 * sin(9 * u - t) + 9 * sin(18 * u - 2 * t);
    const drum = (u: number) => 55 * gain * sin(64 * u) * Math.exp(-19 * (u % .25));
    for (const i of range(2)) {
      const y = 195 + (i ? 65 : -65) * a;
      const color = i ? coral : blue;
      const fn = (u: number) => (i ? drum : wave)(u) + (1 - a) * (i ? wave : drum)(u);
      s.line(65, y, 575, y);
      ribbon(s, 65, y, 510, fn, color);
      const p = ((t + 1.66) / 5.4) % 1;
      spark(s, 65 + p * 510, y - fn(p), gold, 6);
    }
    s.text(320, 347, 'Drums   ' + Math.round(gain * 100) + '%', coral);
  },
];

const notes: Shot[] = [
  (s, t) => {
    const times = [1.02, 3.05, 6.44, 8.52];
    for (const [i, y] of [272, 181, 108, 224].entries()) {
      const start = times[i];
      const duration = [1.42, 2.38, 1.55, 1.88][i];
      const x = 89 + 43 * start;
      const fn = (u: number) => 9 * sin(u * duration * 4) * Math.sin(Math.PI * u);
      s.line(81, y, 579, y, grid, 1, true);
      s.text(55, y, 'CEGD'[i], t > start ? blue : muted);
      const progress = linear(t, start, start + duration);
      s.curve(x, y, duration * 43, fn, blue + '45', 1, 2);
      if (progress) ribbon(s, x, y, duration * 43, fn, blue, progress);
      if (t > start && t < start + duration) {
        s.arc(55, y, 20, gold, 2, -tau / 4, tau * progress);
        spark(s, x + progress * duration * 43, y - fn(progress), gold, 6);
      }
    }
    cursor(s, 89 + t * 43);
    s.text(320, 348, t < 6 ? 'Higher on the graph = higher pitch' : 'A small bend can stay inside one note', white, 20);
  },
  (s, t) => {
    for (const [i, y] of [262, 152].entries()) {
      const x = i ? 270 : 89;
      const w = i ? 265 : 158;
      const progress = linear(t, i ? 5.42 : 2.23, i ? 7.8 : 3.65);
      s.text(54, y, i ? 'E' : 'C', blue);
      s.curve(x, y, w, u => 9 * sin(6 * u - .5 * t), blue + '99', 1, 2);
      if (progress) {
        s.line(x, y, x + w * progress, y, blue, 14);
        spark(s, x + w * progress, y, gold, 6);
      }
      s.line(x, y - 25, x, y + 25, gold, 2);
      s.layer(ease(progress, .7, 1), () => s.bracket(x, x + w, y - 30, i ? '2.38 s' : '1.42 s', white));
    }
    if (t > 9) cursor(s, 89 + 111 * (t - 9), 86, 299);
    s.text(320, 346, t < 6 ? 'Left edge = start' : 'Width = time held', white);
  },
  (s, t) => {
    const snap = ease(t, 6, 8.6);
    for (const i of range(4)) {
      const x = 102 + 127 * i;
      const offset = [22, -18, 32, -24][i];
      const y = [252, 164, 116, 208][i];
      const dt = t - (t < 6 ? .28 + 1.44 * i : 7.04 + 1.2 * i);
      s.line(x, 94, x, 295, gold, 1 + 3 * pulse(dt));
      s.line(x + offset, 94, x + offset, 295, muted, 1, true);
      const start = x + offset * (1 - snap);
      s.line(start, y, start + 81, y, blue, 15);
      s.text(x, 72, String(i + 1), gold, 18);
      if (dt >= 0) s.layer(pulse(dt), () => s.arc(x, y, 12 + dt * 78, gold));
    }
    cursor(s, 102 + 127 * (t < 6 ? (t - .28) / 1.44 : (t - 7.04) / 1.2), 94, 294);
    s.text(320, 345, t < 6 ? 'Gray = played     Gold = beat' : 'Easier to read, less exact timing', white, 20);
  },
  (s, t) => {
    for (const i of range(6)) {
      const y = 104 + i * 34;
      s.text(57, y, 'eBGDAE'[i], muted, 19);
      s.line(84, y, 571, y, grid, 1 + i * .37);
    }
    for (const [i, string] of [1, 0, 0, 1].entries()) {
      const x = 137 + i * 118;
      const dt = t - 2.03 - 2.52 * i;
      const y = 104 + 34 * string;
      const pos = mix(306, y, ease(dt, -1.75, 0));
      s.layer(ease(dt, -2, -1.6), () => {
        s.curve(84, y, 487, u => 9 * pulse(dt) * sin(u * 3) * sin(dt * 6), blue, 1, 2);
        s.dot(x, pos, ink, 17);
        s.text(x, pos, '1033'[i], white, 25);
        s.text(x, 74, 'CEGD'[i], blue, 18);
        if (dt >= 0 && dt < 2.52) {
          s.arc(x, y, 20 + 5 * pulse(dt), gold);
          s.arc(x, y, 26, gold, 2, -tau / 4, tau * dt / 2.52);
        }
      });
    }
    s.text(320, 349, t < 4.55 ? '1 = first fret on the B string' : '0 = open string     3 = third fret', white, 20);
  },
];

const training: Shot[] = [
  (s, t) => {
    const map = ease(t, 3.5, 6);
    const blend = ease(t, .7, 3);
    const a = (u: number) => 40 * sin(4 * u - t);
    const b = (u: number) => 17 * sin(41 * u - t) + 11 * sin(27 * u + t);
    s.layer(1 - map, () => {
      for (const i of range(2)) {
        const y = mix(i ? 267 : 128, 197, blend);
        const fn = (u: number) => (i ? b : a)(u) + blend * (i ? a : b)(u);
        ribbon(s, 69, y, 502, fn, blend === 1 ? white : i ? coral : blue);
      }
    });
    s.layer(map, () => {
      for (const i of range(12)) for (const j of range(9)) {
        const weight = bell((j - 4 - .55 * sin(i * .12)) * 1.2);
        const x = 65 + i * 22;
        const y = 106 + j * 22;
        s.layer(.12 + .78 * weight + .1 * sin(t + j * .3), () =>
          s.line(x - 3, y, x + 3, y, i === 7 && weight < .2 ? coral : blue, 13));
      }
      const x = mix(65, 197, ease(t, 5, 7.6));
      for (const w of [11, 34 + 3 * sin(t * .6)]) {
        s.polyline([[x-w,194-w],[x+w,194-w],[x+w,194+w],[x-w,194+w],[x-w,194-w]], gold, 2);
      }
      for (const i of range(2)) {
        const y = 151 + i * 95;
        const c = i ? mint : coral;
        const p = ease(t, 7.25 + i, 8.95 + i);
        s.text(460, y - 30, i ? 'Known voice share' : 'Model guess', muted, 18);
        s.line(364, y, 554, y, grid, 8);
        s.line(364, y, 364 + 190 * (i ? .8 : .2) * p, y, c, 8);
        s.text(460, y + 27, Math.round((i ? 80 : 20) * p) + '%', c);
        const u = (t * .65 + i * .5) % 1;
        spark(s, mix(x + 35, 353, u), mix(194, y, u), gold, 3);
      }
    });
    s.text(320, 348, map < .5 ? 'Voice + noise = practice mix' : 'One square in a sound map', white);
  },
  (s, t) => lossPlot(s, t, false),
  (s, t) => lossPlot(s, t, true),
  (s, t) => {
    const old = .8 - .6 / 64;
    const target = mix(.8, .35, ease(t, .5, 3.7));
    for (const i of range(2)) {
      const c = i ? mint : coral;
      const y = i ? 237 : 128;
      const value = i ? target : old;
      const x = 79 + value * 480;
      s.text(77, y - 32, i ? 'New singer' : 'Previous guess', c, 20, 'left');
      s.line(79, y, 559, y, grid, 7);
      s.line(79, y, x, y, c, 7);
      spark(s, x, y, c, 6 + sin(t));
      s.text(x, y + 31, Math.round(value * 100) + '%', c);
      s.curve(294, y - 32, 258, u => 10 * sin(u * (i ? 9 : 7) - t) + 4 * sin(u * 16 + t), c, 1, 2);
    }
    s.layer(ease(t, 3, 4.2), () => {
      const x = 79 + target * 480;
      const end = 79 + old * 480;
      s.line(x, 183, end, 183, gold, 2, true);
      spark(s, mix(x, end, (t * .5) % 1), 183, gold, 4);
    });
    s.text(320, 332, t < 6 ? 'How large is the gap?' : '44 percentage points off', gold, 23);
    if (t > 6) s.text(320, 361, 'A good test uses unfamiliar recordings.', white, 16);
  },
];

function lossPlot(s: Stage, t: number, repeat: boolean) {
  const count = repeat ? 6 : 1;
  const x = (v: number) => 74 + 493 * v;
  const height = (v: number) => 314 * (v - .8) ** 2;
  s.line(74, 295, 567, 295, grid);
  s.line(x(.8), 99, x(.8), 295, mint, 1, true);
  s.curve(74, 295, 493, height, blue, repeat ? 1 : ease(t, 0, 2.5));
  s.text(468, 80, 'Target 80%', mint, 19);
  s.text(76, 75, 'Error', muted, 17);
  let value = .2;
  let attempt = 0;
  for (const i of range(count)) {
    const dt = t - (repeat ? 1.2 + 1.87 * i : 6.25);
    const next = .8 - .6 / 2 ** (i + 1);
    const p = ease(dt, 0, repeat ? 1.22 : 3.2);
    if (p > 0) {
      s.dot(x(value), 295 - height(value), muted, 4);
      value = mix(value, next, p);
      attempt++;
    }
  }
  const y = 295 - height(value);
  s.line(x(value), y, x(value), 295, coral, 1.5, true);
  spark(s, x(value), y, coral, 9);
  s.text(x(value), y - 33, Math.round(value * 100) + '%', coral, 24);
  // Moving samples slide down both sides toward the least error.
  for (const i of range(10)) {
    const u = (t * .27 + i / 10) % 1;
    const v = mix(i % 2 ? 1 : 0, .8, u);
    if (!repeat && t < 2.5) continue;
    s.layer(sin(u / 2), () => s.dot(x(v), 295 - height(v), white, 3));
  }
  s.text(320, 343, repeat ? 'Update ' + attempt + ' of 6' : 'Lower on the curve = smaller mistake', white, 20);
}

const pitches = [0, .68, .18, 1, .29];

// The query and reference share the same geometry, translated in time.
function fingerprint(s: Stage, x: number, y: number, c: string, t: number, progress = 4) {
  const points = pitches.map((p, i) => [x + 77 * i, y - 70 * p]);
  for (const i of range(4)) {
    const [a, b] = points[i];
    const [d, e] = points[i + 1];
    const f = linear(progress, i, i + 1);
    s.line(a, b, mix(a, d, f), mix(b, e, f), c, 2);
    const u = (t + i * .25) % 1;
    if (u < f) spark(s, mix(a, d, u), mix(b, e, u), c, 3);
  }
  for (const [i, [a, b]] of points.entries()) {
    if (progress >= i) spark(s, a, b, c, 6);
  }
}

const recognition: Shot[] = [
  (s, t) => {
    const time = [2.5, 3.56, 5.08, 6.36, 7.72];
    const clean = ease(t, 5, 10);
    for (const i of range(220)) {
      const x = 57 + (i * 89.41) % 524;
      const y = 91 + (i * i * 59.57) % 194;
      s.layer((1 - .94 * clean) * (.36 + .24 * sin(i * .42 + t * .56)), () =>
        s.dot(x, y + 5 * sin(i * .32 + t), muted, 1.5 + cos(i * .34)));
    }
    for (const [i, p] of pitches.entries()) {
      const x = 59 + time[i] * 54;
      const y = 269 - p * 157;
      const dt = t - time[i];
      s.layer(.22 + .78 * ease(dt, -.17, 0), () => {
        spark(s, x, y, blue, 6 + 2 * sin(dt * .6));
        if (dt > 0) s.layer(pulse(dt * .5), () => s.arc(x, y, 9 + 56 * dt, blue));
      });
    }
    cursor(s, 59 + 54 * (t % 9.6));
    s.text(320, 346, clean < .5 ? 'Listen through the noise' : 'Keep the strongest peaks', white);
  },
  (s, t) => {
    const offset = 125 * ease(t, 6, 10.5);
    fingerprint(s, 88 + offset, 203, blue, t, linear(t, .6, 6.44) * 4);
    const x = 88 + offset;
    s.layer(ease(t, 1.8, 3.2), () => {
      s.line(x, 213, x, 267, muted, 1, true);
      s.line(x + 77, 169, x + 77, 267, muted, 1, true);
      s.bracket(x, x + 77, 267, 'Gap', gold);
      s.text(x, 118, '430 Hz', blue, 17);
      s.text(x + 77, 88, '775 Hz', blue, 17);
    });
    s.text(320, 339, t < 6 ? 'Two pitches + one time gap' : 'Move the pair. The gap stays the same.', white, 20);
  },
  (s, t) => {
    const a = ease(t, 6.1, 10);
    const x = 78 + 156 * a;
    for (const [i, p] of pitches.entries()) {
      const y = 170 - 70 * p;
      s.line(234 + 77 * i, y, x + 77 * i, y + 128, a > .98 ? mint : muted, 1.5, true);
    }
    fingerprint(s, 234, 170, blue, t);
    fingerprint(s, x, 298, coral, t);
    s.text(63, 99, 'Library', blue, 19, 'left');
    s.text(63, 212, 'Clip', coral, 19, 'left');
    s.line(78, 325, 546, 325, grid, 2);
    for (const i of range(10)) s.text(78 + i * 52, 347, i + 's', muted, 15);
    spark(s, x, 325, gold);
  },
  (s, t) => {
    fingerprint(s, 166, 147, blue, t);
    for (const i of range(6)) {
      const x = 100 + i * 88;
      s.line(x, 195, x, 303, grid, 1, true);
      s.text(x, 322, i + 's', muted, 17);
    }
    for (const i of range(4)) {
      const dt = t - 3.75 - i * 1.2;
      const u = ease(dt, 0, 1.1);
      const x = mix(205 + 77 * i, 364, u);
      const y = mix(147 - (pitches[i] + pitches[i + 1]) * 35, 288 - i * 27, u) - 51 * sin(u / 2);
      s.layer(ease(dt, -1, 0), () => {
        s.line(x - 25 * u, y, x + 25 * u, y, coral, 13);
        spark(s, x, y, gold, 5);
      });
    }
    s.layer(ease(t, 8.6, 9.4), () => {
      s.arc(364, 322, 20 + 2 * sin(t), mint);
      s.text(320, 363, 'Four votes for a 3-second shift', mint, 19);
    });
  },
];
const movies = { tour, frequencies, stems, notes, training, recognition };
