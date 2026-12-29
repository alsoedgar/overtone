import {
  blue, coral, ease, gold, grid, ink, linear, mint, mix, muted, tau, title, violet, white,
  windowAt, type Scene, type Stage,
} from './lessonMotion';

function voice(u: number): number {
  const part = Math.min(2, Math.floor(3 * u));
  const v = 3 * u - part;
  return 35 * Math.sin(Math.PI * v) ** .65 * Math.sin(tau * [4, 5, 6][part] * v);
}

function drum(u: number): number {
  const v = u * 4 % 1;
  return 42 * Math.exp(-5 * v) * Math.sin(tau * (10 * v - 4 * v * v));
}

// The grooves rotate under two fixed reflections. The center label turns with
// the record, while the outside bars respond to the two example signals.
function record(s: Stage, t: number, gain: number): void {
  s.halo(0, 0, 170, violet);
  s.dot(0, 0, '#060814', 91);
  s.arc(0, 0, 91, '#8597c4', 1.5);
  for (let r = 39; r <= 87; r += 3) {
    s.arc(0, 0, r, r % 7 ? '#292e4b' : '#505679', 1);
    for (const angle of [0, Math.PI]) {
      s.arc(0, 0, r, '#a5b6dd40', 2, angle - 1.4, .76);
      s.arc(0, 0, r, '#d8dcfa60', 1.5, angle - 1.32, .29);
    }
  }
  s.place(0, 0, 1, tau * t * 2.4, () => {
    s.dot(0, 0, violet, 35);
    s.arc(0, 0, 29, ink, 1.5, .3, Math.PI);
    s.arc(0, 0, 25, ink, 1.5, .3, Math.PI);
    s.dot(0, 0, ink, 13);
    s.dot(0, 0, white, 4);
    s.dot(0, -24, ink, 3);
  });
  for (let i = 0; i < 96; i++) {
    const angle = tau * i / 96;
    const u = (i / 96 + t * 1.6) % 1;
    const r = 99 + .51 * Math.abs(voice(u) * gain + drum(u));
    const x = Math.cos(angle);
    const y = Math.sin(angle);
    s.line(x * 96, y * 96, x * r, y * r, i < 48 ? coral : blue, 2.8);
  }
}

function branch(s: Stage, t: number, y: number, color: string, level: number): void {
  const path = (u: number) => mix(194, y, ease(u, .14, .94));
  for (let j = -3; j <= 3; j++) {
    s.curve(240, 0, 130, u => -path(u) + j * (1 + 3 * Math.sin(u * Math.PI)),
      j === 0 ? color : color + '42', 1, j === 0 ? 2.5 : 1.1);
  }
  for (let j = 0; j < 3; j++) {
    const u = (t * 1.55 + j / 3) % 1;
    s.dot(240 + 130 * u, path(u), white, 1.5 + level * 2.2, true);
  }
}

export const tour: Scene = (s, t, volume) => {
  title(s, t, ['One song. Two parts.', 'What gives the drums away?',
    'The tune inside the voice', 'Your turn to sing']);
  const gain = volume / 100;
  const expand = ease(t, .91, 1.27);
  const zoom = ease(t, 1.86, 2.21);
  const notes = ease(t, 2.44, 2.92);
  const staff = ease(t, 2.98, 3.38);
  const x = mix(371, 64, expand);
  const width = 604 - x;
  const voiceY = mix(134, 201, zoom);
  const drumY = mix(268, 255, expand);
  const scan = linear(t, 1.15, 1.89);
  const current = linear(t, 2.04, 2.55);
  const level = mix(gain, 1, zoom);
  s.layer(1 - expand, () => {
    s.place(137 - expand * 150, 194, 1, 0, () => record(s, t, gain));
    branch(s, t, 134, blue, gain);
    branch(s, t, 268, coral, 1);
    s.layer(1 - ease(expand, 0, .47), () => {
      s.text(137, 337, 'Recording', white, 22);
      s.text(489, 77, 'Voice', blue, 23);
      s.text(489, 337, 'Drums', coral, 23);
    });
  });
  s.layer(1 - notes, () => {
    s.halo(x + width * .5, voiceY, 144, blue);
    s.line(x, voiceY, 604, voiceY);
    s.layer(1 - zoom, () => {
      s.halo(x + width * .5, drumY, 103, coral);
      s.line(x, drumY, 604, drumY);
      s.curve(x, drumY, width, drum, coral + '33', 1, 9);
      s.curve(x, drumY, width, drum, coral, 1, 2.6);
      const u = (t * 1.45) % 1;
      s.layer(1 - expand, () => {
        s.dot(x + u * width, drumY - drum(u), white, 4, true);
        s.dot(x + u * width, voiceY - voice(u) * gain, white, 4, true);
      });
    });
    s.curve(x, voiceY, width, u => voice(u) * level, blue + '26', 1, 10);
    s.curve(x, voiceY, width, u => voice(u) * level, blue);
    s.layer(expand * (1 - zoom), () => {
      const at = x + width * scan;
      s.layer(windowAt(t, 1.25, 1.84, .16), () => {
        s.text(321, 78, 'Sustained voice', blue, 23);
        s.text(321, 334, 'Short hits', coral, 23);
      });
      for (let i = 0; i < 4; i++) {
        const peak = x + (i * .25 + .017) * width;
        const lit = ease(at, peak - 45, peak);
        s.layer(.18 + .82 * lit, () => {
          s.box(peak - 12, drumY - 54, 37, 108, coral + '28');
          s.arrow(peak + 5, drumY - 68, peak + 5, drumY - 41, coral);
        });
      }
      s.line(at, 92, at, 306, white + 'aa', 1.4, true);
      s.dot(at, voiceY - voice(scan) * gain, blue, 5, true);
      s.dot(at, drumY - drum(scan), coral, 5, true);
    });
    s.layer(zoom, () => {
      const at = x + width * current;
      s.box(at - 18, voiceY - 57, 36, 114, blue + '30');
      s.dot(at, voiceY - voice(current), gold, 6, true);
      s.layer(windowAt(t, 2.16, 2.49, .14), () =>
        s.text(320, 319, 'Closer waves mean higher pitch', gold, 23));
    });
  });
  s.layer(notes, () => {
    s.layer(staff, () => {
      for (let j = 0; j < 5; j++) s.line(68, 103 + j * 26, 577, 103 + j * 26, muted, 1.5);
      s.line(68, 103, 68, 207, muted);
      s.line(577, 103, 577, 207, muted);
      s.line(138, 233, 182, 233, white, 2);
      // The crossover of a treble clef marks the G line.
      s.path('M106 196c-27-29 20-43 25-14c5 38-59 42-49-5C87 154 140 113 109 79C83 106 128 227 111 244q-15 12-21-5', white, 4);
      s.dot(92, 239, white, 6);
    });
    const read = linear(t, 3.34, 3.94) * 3;
    const playX = 80 + 480 * read / 3;
    s.layer(staff, () => {
      s.halo(playX, 175, 85, gold);
      s.line(playX, 85, playX, 251, gold + '90', 1.5);
    });
    ['C', 'E', 'G'].forEach((name, i) => {
      const px = 160 + i * 160;
      const py = mix(201, mix(242 - i * 60, 233 - i * 26, staff), notes);
      const w = mix(131, 25, staff);
      const lit = windowAt(read, i + .12, i + .88, .12);
      const color = lit > .2 ? gold : blue;
      s.layer(.45 + .55 * ease(t, 2.4 + i * .17, 2.61 + i * .17), () => {
        s.place(px, py, 1 + lit * .18, -.28 * staff, () => s.box(-w / 2, -9, w, 18, color, 12));
        s.line(px + w / 2 - 1, py, px + w / 2 - 1, py - 77 * staff, color, 3);
        s.text(px, mix(py + 38, 283, staff), name, color, 25);
      });
    });
    s.layer(windowAt(t, 2.8, 3.1, .14), () => s.text(320, 344, 'Three rising notes', white, 22));
    s.layer(ease(t, 3.24, 3.42), () => s.text(320, 344, 'Follow the notes over the backing track', white, 22));
  });
};

const phrase = [
  { name: 'C', string: 1, fret: 1, x: 113, y: 268, width: 68 },
  { name: 'E', string: 0, fret: 0, x: 210, y: 168, width: 114 },
  { name: 'G', string: 0, fret: 3, x: 372, y: 99, width: 74 },
  { name: 'D', string: 1, fret: 3, x: 472, y: 218, width: 90 },
];

function fretboard(s: Stage, t: number, index: number): void {
  const { name, string, fret } = phrase[index];
  const y = 209 + string * 21;
  const nut = 124;
  const fretWidth = 117;
  const finger = fret ? nut + fret * fretWidth - 22 : nut - 18;
  const vibration = Math.sin(t * tau * 44) * 4 * (1 - (t * 4 % 1));
  s.box(83, 196, 503, 132, '#201c29', 8);
  for (let k = 0; k < 16; k++) {
    s.line(91, 200 + k * 8, 581, 201 + k * 8, '#704c4038', 2);
  }
  s.box(nut - 4, 196, 9, 132, white, 2);
  for (let i = 1; i < 4; i++) {
    s.line(nut + i * fretWidth, 196, nut + i * fretWidth, 327, muted, 4);
  }
  s.dot(nut + fretWidth * 2.5, 261, '#c7a78b', 7);
  ['E', 'B', 'G', 'D', 'A', 'E'].forEach((label, j) => {
    const py = 209 + 21 * j;
    const color = j === string ? gold : '#8292aa';
    s.text(59, py, label, color, 18);
    if (j === string) {
      s.line(85, py, finger, py, gold + '80', 2);
      s.curve(finger, py, 585 - finger, u => Math.sin(u * Math.PI) * vibration, color, 1, 3);
    } else {
      s.line(85, py, 584, py, color, 1 + .4 * j);
    }
  });
  s.halo(finger, y, 45, gold);
  s.dot(finger, y, ink, 14);
  s.arc(finger, y, 13, gold, 2.5);
  if (fret) s.dot(finger, y, gold, 8, true);
  s.text(321, 357, name + '  ·  ' + (fret ? 'Fret ' + fret + ' on the ' + (string ? 'B' : 'high E') + ' string' :
    'Open high E string'), gold, 22);
}

export const notes: Scene = (s, t, snap) => {
  title(s, t, ['Play a phrase by ear', 'How long did it ring?', 'Finding the beat', 'Where do your fingers go?']);
  const group = ease(t, .94, 1.38);
  const gridIn = ease(t, 1.94, 2.18);
  const tab = ease(t, 2.98, 3.2);
  const gridOut = 1 - ease(t, 2.9, 3.04);
  const scan = linear(t, 0, .94) * 540 + 64;
  const chosen = Math.min(3, Math.floor(linear(t, 3.15, 3.99) * 4));
  s.layer(gridOut, () => {
    for (const { name, y } of phrase) {
      s.text(45, y, name, muted);
      s.line(74, y, 604, y);
    }
    s.layer(1 - ease(group, 0, .5), () => {
      s.line(scan, 77, scan, 304, white + '80', 1.4, true);
      s.halo(scan, 183, 90, blue);
      s.text(320, 343, 'Time moves to the right →', muted);
    });
  });
  s.layer(ease(tab, .28, 1), () => {
    for (let j = 0; j < 6; j++) s.line(69, 79 + j * 16, 581, 79 + j * 16, j < 2 ? muted : grid, 1 + .15 * j);
    fretboard(s, t, chosen);
  });
  phrase.forEach(({ x, y, name, width, string, fret }, i) => {
    const beat = 96 + 130 * i;
    const start = mix(x, beat, ease(t, 2.26 + i * .1, 2.56 + i * .1) * snap / 100);
    const py = mix(y, 79 + 16 * string, tab);
    const w = mix(width, 31, tab);
    const amount = linear(scan, x, x + width);
    const wave = (u: number) => 4 * Math.sin(tau * u * 3) + 1.7 * Math.sin(43 * u);
    s.layer(1 - group, () => {
      // The broad band is the loudness envelope. Its center follows the pitch.
      for (let k = 0; k < width; k += 3) {
        const u = k / width;
        const dy = 21 * Math.sin(Math.PI * u) ** .48 * (.75 + .23 * Math.sin(34 * k));
        s.line(x + k, y - dy, x + k, y + dy, blue + (amount > u ? '77' : '32'), 2);
      }
      s.curve(x, y, width, wave, blue + '80');
      s.curve(x, y, width, wave, blue, amount);
      if (amount > 0 && amount < 1) s.dot(scan, y - wave(amount), white, 5, true);
    });
    s.layer(gridIn * gridOut, () => {
      const tap = ease(t, 2 + i * .12, 2.16 + i * .12);
      s.line(beat, 70, beat, 304, tap ? gold : grid, 1.6, true);
      s.text(beat, 326, String(i + 1), gold);
      s.line(x, y + 23, x + width, y + 23, muted, 3);
      if (tap > 0 && tap < 1) s.halo(beat, 326, 42, gold);
    });
    s.layer(group, () => {
      const active = tab > .5 && chosen === i;
      const color = active ? gold : blue;
      const height = mix(16, 13, tab);
      if (active) s.halo(start + w / 2, py, 45, gold);
      s.box(start, py - height, w, height * 2, color, 7);
      s.text(start + w / 2, py, tab < .5 ? name : String(fret), ink, 22);
    });
  });
  s.layer(ease(group, .5, 1) * (1 - ease(gridIn, 0, .46)), () => {
    const length = ease(t, 1.33, 1.86);
    s.bracket(210, 210 + 114 * length, 132, 'Duration', gold);
    s.arrow(166, 214, 210, 187, gold);
    s.text(124, 219, 'Start', gold);
    s.text(320, 340, 'Wider blocks last longer', white, 23);
  });
  s.layer(ease(gridIn, .48, 1) * gridOut, () => s.text(320, 358, 'Beat', muted, 21));
};

export function trainingGuess(rate: number, n: number): number {
  return 80 - 60 * (1 - rate / 100) ** n;
}

function network(s: Stage, t: number, guess: number, target: number): void {
  // The compact separator pools twice, then restores the resolution twice.
  // The two sideways connections bring fine detail back into the larger maps.
  const layers = [
    [196, 123, 8], [237, 206, 4], [307, 260, 2], [377, 206, 4], [418, 123, 8],
  ];
  const time = t * 2.4 % 1;
  const change = ease(t, 3.08, 3.44);
  s.halo(307, 183, 169, violet);
  for (let i = 0; i < 9; i++) {
    for (let j = 0; j < 13; j++) {
      const note = j === 5 || j === 2;
      const hit = i === 4 || i === 7;
      const color = hit && note ? gold : note ? blue : hit ? coral : grid;
      s.layer(note ? .95 - .52 * change : hit ? .48 + .52 * change : .48, () =>
        s.box(29 + i * 12, 113 + j * 12, 10, 10, color, 2));
    }
  }
  s.arc(82, 178, 11 + 3 * Math.sin(tau * time), gold, 2.5);
  s.layer(1 - time, () => s.dot(82, 178, gold, 6, true));

  const paths = [[133, 178], ...layers, [487, 178]];
  for (let i = 0; i < paths.length - 1; i++) {
    const [x, y] = paths[i];
    const [endX, endY] = paths[i + 1];
    const u = linear(time * 6, i, i + 1);
    s.line(x, y, endX, endY, violet + '36', 8);
    s.line(x, y, endX, endY, violet, 2);
    if (u > 0 && u < 1) s.dot(mix(x, endX, u), mix(y, endY, u), white, 5, true);
  }
  for (let i = 0; i < 2; i++) {
    const [x, y] = layers[i];
    const end = layers[4 - i][0];
    const u = linear(time * 6, 1 + i, 5 - i);
    s.line(x, y, end, y, blue + 'ac', 2, true);
    if (u > 0 && u < 1) s.dot(mix(x, end, u), y, blue, 4, true);
  }
  layers.forEach(([x, y, cells], i) => {
    const size = cells === 8 ? 8 : cells === 4 ? 11 : 14;
    const half = size * cells / 2;
    const pulse = Math.exp(-Math.abs(time * 6 - i - 1) * 4);
    s.box(x - half - 4, y - half - 4, 2 * half + 8, 2 * half + 8, '#25223f');
    for (let j = 0; j < cells; j++) {
      for (let k = 0; k < cells; k++) {
        const band = k === Math.floor(cells * .4);
        const strength = Math.sin(j * 5 + k * 7 + i + change) ** 2;
        s.layer(.22 + strength * .37 + pulse * .41, () => {
          s.box(x - half + j * size, y - half + k * size,
            size - 1.5, size - 1.5, band ? blue : violet, 1.5);
        });
      }
    }
  });
  s.text(307, 99, 'Detail', blue, 21);
  s.text(307, 177, 'Wider view', violet, 21);
  s.arc(542, 189, 57, grid, 10);
  s.arc(542, 189, 57, coral, 10, -tau / 4, tau * guess / 100);
  s.text(542, 189, Number(guess.toFixed(1)) + '%', coral, 24);
  s.text(84, 303, 'Sound map', muted, 20);
  s.text(307, 303, 'U-Net', violet, 21);
  s.text(542, 303, t < 3 ? 'Guess' : 'Old guess', coral, 21);
  s.text(320, 350, 'Known voice share  ' + target + '%', blue, 23);
}

export const training: Scene = (s, t, rate) => {
  title(s, t, ['Can a model find the voice?', 'A smaller mistake sits lower',
    'Compare, adjust, repeat', 'Try a singer it has never heard']);
  const plot = windowAt(t, 1.13, 2.9, .2);
  const updates = ease(t, 1.49, 1.87) + 5 * linear(t, 2.04, 2.87);
  const n = Math.floor(updates);
  const u = ease(updates - n, .02, .86);
  const guess = mix(trainingGuess(rate, n), trainingGuess(rate, n + 1), u);
  const target = Math.round(mix(80, 35, ease(t, 3.08, 3.44)));
  s.layer(1 - ease(plot, 0, .6), () => network(s, t, guess, target));
  s.layer(ease(plot, .42, 1), () => {
    // Plot squared error, using the very same update as the slider readout.
    const x = (v: number) => 76 + v * 4.98;
    const y = (v: number) => 274 - .0305 * (v - 80) ** 2;
    const gap = 80 - guess;
    s.halo(x(80), 240, 123, blue);
    s.arrow(62, 295, 62, 77, muted);
    s.arrow(62, 295, 596, 295, muted);
    s.place(34, 186, 1, -Math.PI / 2, () => s.text(0, 0, 'Mistake', muted, 22));
    for (let i = 0; i <= 100; i += 20) {
      s.line(x(i), 290, x(i), 301, muted);
      s.text(x(i), 320, i + '%', muted, 19);
    }
    s.curve(x(0), 0, x(100) - x(0), a => -y(a * 100), violet + '39', 1, 10);
    s.curve(x(0), 0, x(100) - x(0), a => -y(a * 100), violet);
    s.line(x(80), 161, x(80), 292, blue, 2, true);
    s.text(x(80), 137, 'Target 80%', blue);
    for (let i = 0; i <= n; i++) {
      const v = trainingGuess(rate, i);
      s.dot(x(v), y(v), coral, 4);
    }
    s.line(x(guess), y(guess), x(guess), 291, coral, 2);
    s.dot(x(guess), y(guess), coral, 10, true);
    s.dot(x(guess) - 2, y(guess) - 3, white, 3);
    s.text(317, 86, 'Guess  ' + Number(guess.toFixed(1)) + '%', coral, 25);
    s.text(320, 359, 'Gap  ' + Number(gap.toFixed(1)) + ' points', gold, 22);
  });
};

const landmarks = [[58, 36], [115, -17], [196, 18], [266, -40], [339, 9]];
const matchShift = 3;
export const clipDrag = { start: 2.24, end: 3, pixelsPerUnit: 38 };

export const recognition: Scene = (s, t, shift) => {
  title(s, t, ['A few seconds in a noisy room', 'A fingerprint made of gaps',
    'Can you line them up?', 'Four clues, one answer']);
  const pairs = ease(t, .91, 1.55);
  const compare = ease(t, 1.86, clipDrag.start);
  const votes = ease(t, 3.06, 3.37);
  const rate = clipDrag.pixelsPerUnit;
  // First let the viewer slide the clip, then show the offset independently
  // recovered from the four pairs, even if the slider was left untouched.
  const align = ease(t, 3.04, 3.35);
  const dx = mix(122, mix(shift, matchShift, align) * rate, compare);
  const rowY = mix(188, mix(141, 108, votes), compare);
  const otherY = mix(285, 217, votes);
  const matched = Math.abs(dx - matchShift * rate) < .5;
  const drawRow = (y: number, offset: number, reference: boolean) => {
    const color = reference ? blue : coral;
    const spread = 1.65 - .65 * compare;
    s.halo(295, y, 145, color);
    for (let i = 0; i < 85; i++) {
      const px = 35 + i * 6.8;
      const py = y + Math.sin(i * 47 + (reference ? 7 : 0)) * 39 * spread;
      const brightness = Math.cos(11 * i + tau * t * 1.7);
      s.dot(px, py, brightness > .6 ? '#526685' : grid, 1.8 + brightness);
    }
    landmarks.forEach(([x, dy], i) => {
      const px = x + offset;
      const py = y + dy * spread;
      if (i) {
        const [a, b] = landmarks[i - 1];
        const u = linear(pairs * 4, i - 1, i);
        const ex = mix(a, x, u) + offset;
        const ey = y + mix(b, dy, u) * spread;
        s.line(a + offset, y + b * spread, ex, ey, color + '28', 10);
        s.line(a + offset, y + b * spread, ex, ey, color, 2.4);
      }
      const fire = ease(t, i * .14, i * .14 + .24);
      s.dot(px, py, color, 3 + 3.5 * fire, true);
      s.dot(px, py, white, 2.3);
      s.layer(1 - compare, () => {
        const pulse = (t * 1.1 + 1 - .14 * i) % 1;
        s.layer((1 - pulse) * fire, () => s.arc(px, py, 8 + 19 * pulse, color, 1.5));
      });
    });
  };
  drawRow(rowY, dx, false);
  s.layer(1 - ease(compare, .05, .56), () => {
    s.layer(1 - pairs, () => {
      const x = 50 + 536 * linear(t, .01, .84);
      s.line(x, 87, x, 298, gold + '95', 2);
      s.dot(x, 87, gold, 4, true);
      s.layer(1 - ease(pairs, 0, .45), () => s.text(320, 335, 'Keep the strongest peaks', coral, 23));
    });
    s.layer(ease(pairs, .5, 1), () => {
      s.bracket(115 + dx, 196 + dx, 103, 'Time gap', gold);
      s.line(115 + dx, 103, 115 + dx, 153, gold, 1.5, true);
      s.line(196 + dx, 103, 196 + dx, 209, gold, 1.5, true);
      s.text(320, 335, 'Two pitches + the time between them', gold, 23);
    });
  });
  s.layer(ease(compare, .48, 1), () => {
    const referenceX = matchShift * rate;
    drawRow(otherY, referenceX, true);
    landmarks.forEach(([x, dy], i) => {
      const upper = x + dx;
      const lower = x + referenceX;
      const pulse = (t * 2.4 + 1 - i * .12) % 1;
      s.line(upper, rowY + dy, lower, otherY + dy,
        matched ? mint : muted + '83', matched ? 2 : 1.5, !matched);
      if (matched) s.dot(lower, mix(rowY, otherY, pulse) + dy, mint, 4, true);
    });
    s.layer(1 - ease(votes, 0, .55), () => {
      s.text(32, 80, 'Clip', coral, 21, 'left');
      s.text(606, 80, '+' + Math.round(shift) + ' s', coral, 21, 'right');
      s.text(32, 250, 'Library', blue, 21, 'left');
      s.text(320, 352, matched ? 'All five peaks line up' : 'Same pattern, different starting time',
        matched ? mint : gold, 22);
    });
    s.layer(ease(votes, .55, 1), () => {
      s.text(105, 290, 'Pair votes', muted, 20);
      // All four adjacent pairs have the same offset in the unshifted data.
      for (let i = 0; i <= 6; i++) {
        const x = 105 + i * 72;
        s.text(x, 352, '+' + i + ' s', i === matchShift ? mint : muted, 19);
        s.line(x - 23, 329, x + 23, 329, i === matchShift ? mint : grid, 3);
      }
      s.layer(ease(t, 3.8, 3.95), () => {
        s.halo(321, 310, 72, mint);
        s.text(480, 290, 'Match at +3 s', mint, 24);
      });
      for (let i = 0; i < 4; i++) {
        const u = ease(t, 3.32 + i * .10, 3.54 + i * .10);
        const startX = (landmarks[i][0] + landmarks[i + 1][0]) / 2 + referenceX;
        s.layer(Math.min(u * 4, 1), () => {
          const x = mix(startX, 105 + 72 * matchShift, u);
          const y = mix(otherY, 318 - i * 13, u);
          s.box(x - 20 * u, y - 5, 4 + u * 36, 10, mint, 4);
        });
      }
    });
  });
};
