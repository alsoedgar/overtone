import {
  blue, coral, ease, gold, grid, linear, mix, muted, tau, title, violet, white,
  windowAt, type Scene, type Stage,
} from './lessonMotion';

// Use the very same two tones for the wave, circular projection and spectrum.
// Four periods of the low tone fit in the slice. These small diagrams use the
// direct Fourier sum for arbitrary probe frequencies. Studio uses an FFT.
const samples = 256;
export const lowHz = 220;
export const highGain = .65;
const slice = 4 / lowHz;

function lowWave(u: number): number {
  return Math.sin(tau * lowHz * u * slice);
}

function highWave(hz: number, u: number): number {
  return highGain * Math.sin(tau * hz * u * slice);
}

export function sampleMix(hz: number, u: number): number {
  return lowWave(u) + highWave(hz, u);
}

export function projectTone(hz: number, probe: number): { x: number; y: number; strength: number } {
  let x = 0;
  let y = 0;
  for (let i = 0; i < samples; i++) {
    const u = i / samples;
    const phase = tau * probe * u * slice;
    const height = sampleMix(hz, u);
    x += height * Math.cos(phase);
    y -= height * Math.sin(phase);
  }
  return { x: x / samples, y: y / samples, strength: 2 * Math.hypot(x, y) / samples };
}

let lastSpectrum: { hz: number; heights: number[] } | undefined;
export function spectrum(hz: number): number[] {
  if (!lastSpectrum || lastSpectrum.hz !== hz) {
    const heights = Array.from({ length: 361 }, (_, i) => projectTone(hz, i * 2).strength);
    lastSpectrum = { hz, heights };
  }
  return lastSpectrum.heights;
}

function spinningWave(s: Stage, turns: number, time: number, y: number, color: string): void {
  const cx = 105;
  const radius = 44;
  const x = 188;
  const phase = tau * turns * time;
  const py = y - radius * Math.sin(phase);
  const px = cx + radius * Math.cos(phase);
  s.halo(cx, y, 86, color);
  s.arc(cx, y, radius, color + '75');
  s.line(cx - radius, y, cx + radius, y);
  s.line(cx, y - radius, cx, y + radius);
  s.arc(cx, y, radius, color, 3, -phase, phase % tau);
  s.line(cx, y, px, py, color, 2.5);
  s.line(px, py, x + 393 * time, py, color + '95', 1.6, true);
  s.dot(px, py, color, 5, true);
  const wave = (u: number) => radius * Math.sin(tau * turns * u);
  s.line(x, y, x + 393, y);
  s.curve(x, y, 393, wave, color + '66');
  s.curve(x, y, 393, wave, color, time);
  s.dot(x + 393 * time, py, white, 4);
}

function winding(s: Stage, hz: number, probe: number, amount: number): void {
  const cx = 163;
  const cy = 196;
  const { x, y, strength } = projectTone(hz, probe);
  const radius = 56;
  const scale = 31;
  const trace: number[][] = [];
  s.layer(amount, () => {
    s.halo(cx, cy, 142, violet);
    for (const r of [28, radius, 84, 112]) s.arc(cx, cy, r, grid, 1);
    for (let i = 0; i < 12; i++) {
      const angle = i * tau / 12;
      s.line(cx, cy, cx + Math.cos(angle) * 112, cy + Math.sin(angle) * 112, grid, 1);
    }
    s.arc(cx, cy, radius, violet + '65', 1.5);
  });
  // Curl the same samples onto the circle from left to right. A positive
  // sample sits outside the ring and a negative one sits inside it.
  for (let i = 0; i <= 512; i++) {
    const u = i / 512;
    const phase = -tau * probe * u * slice;
    const height = sampleMix(hz, u);
    const r = radius + scale * height;
    const rolled = ease(amount * 1.8, u * .8, 1 + u * .8);
    trace.push([
      mix(50 + 540 * u, cx + r * Math.cos(phase), rolled),
      mix(192 - 42 * height, cy + r * Math.sin(phase), rolled),
    ]);
  }
  s.polyline(trace, white, 3 - amount);
  s.layer(amount, () => {
    s.polyline(trace, violet + '26', 8);
    s.polyline(trace, violet, 2.2);
  });
  const [tx, ty] = trace[Math.round(512 * amount)];
  s.dot(tx, ty, gold, 4, true);
  // Only the displacement from the neutral circle contributes to the sum.
  // Magnify the net displacement to make the direction easy to see.
  s.layer(ease(amount, .82, 1), () => {
    s.dot(cx, cy, white, 3);
    s.line(cx, cy, cx + 130 * x, cy + 130 * y, gold, 3.5);
    s.dot(cx + 130 * x, cy + 130 * y, gold, 6, true);
  });
  s.layer(ease(amount, .58, .95), () => {
    s.text(cx, 341, Math.round(probe) + ' Hz', violet, 25);
    s.text(458, 118, 'Match strength', white, 24);
    s.box(338, 163, 240, 18, grid, 9);
    s.box(338, 163, Math.max(1, 222 * strength * ease(amount, .8, 1)), 18, gold, 9);
    const verdict = strength > .52 ? 'Pulls together' : 'Mostly cancels';
    s.text(458, 246, amount < .95 ? 'Wrap the wave' : verdict, gold, 24);
  });
}

// The visible part of the graph spans 720 Hz across 540 stage pixels.
export const peakDrag = { start: 3.48, end: 4, pixelsPerUnit: 540 / 720 };

export const frequencies: Scene = (s, t, value) => {
  const hz = Math.round(value);
  title(s, t, ['Why does one sound higher?', 'Two tones hide in one wave',
    'Try a different spin', 'The peaks give them away']);
  const highTurns = 2 * hz / lowHz;
  const intro = 1 - ease(t, .92, 1.12);
  s.layer(intro, () => {
    const time = linear(t, 0, .94);
    spinningWave(s, 2, time, 128, blue);
    spinningWave(s, highTurns, time, 270, coral);
    s.layer(ease(intro, .5, .96), () => {
      s.text(385, 195, lowHz + ' Hz', blue, 22);
      s.text(385, 341, hz + ' Hz', coral, 22);
    });
  });
  s.layer(t < 1.86 ? 1 - intro : 0, () => {
    const merge = ease(t, 1.15, 1.72);
    const low = (u: number) => 42 * lowWave(u);
    const high = (u: number) => 42 * highWave(hz, u);
    const sum = (u: number) => 42 * sampleMix(hz, u);
    const scan = linear(t, 1.06, 1.86);
    const at = 50 + 540 * scan;
    s.layer(1 - merge, () => {
      const y1 = mix(122, 192, merge);
      const y2 = mix(264, 192, merge);
      s.curve(50, y1, 540, low, blue);
      s.curve(50, y2, 540, high, coral);
      s.dot(at, y1 - low(scan), blue, 5, true);
      s.dot(at, y2 - high(scan), coral, 5, true);
    });
    s.layer(ease(merge, .12, .82), () => {
      s.halo(at, 192, 115, violet);
      s.line(50, 192, 590, 192);
      s.curve(50, 192, 540, sum, white + '59');
      s.curve(50, 192, 540, sum, white, scan);
      s.line(at, 192, at, 192 - low(scan), blue, 6);
      s.line(at, 192 - low(scan), at, 192 - sum(scan), coral, 5);
      s.dot(at, 192 - sum(scan), gold, 5, true);
    });
    s.layer(windowAt(t, 1.13, 1.72, .11), () => {
      s.text(185, 343, lowHz + ' Hz', blue, 24);
      s.text(246, 343, '+', white, 26);
      s.text(311, 343, hz + ' Hz', coral, 24);
      s.text(433, 343, '=   one mix', white, 24);
    });
  });
  s.layer(t < 1.86 ? 0 : 1 - ease(t, 2.88, 3), () => {
    winding(s, hz, mix(165, lowHz, ease(t, 2.4, 2.74)), linear(t, 1.86, 2.29));
  });
  s.layer(ease(t, 2.92, 3.08), () => {
    const data = spectrum(hz);
    const scan = linear(t, 3.05, peakDrag.start);
    const x = 44 + 540 * scan;
    const height = (u: number) => data[Math.round(u * 360)] * 136;
    s.curve(44, 108, 540, u => sampleMix(hz, u) * 24, white, 1, 2);
    s.arrow(44, 298, 602, 298, muted);
    for (let i = 0; i <= 12; i++) s.line(44 + 45 * i, 291, 44 + 45 * i, 298, muted);
    s.curve(44, 298, 540, height, violet + '40', 1, 2);
    s.curve(44, 298, 540, height, violet, scan, 3);
    for (const [pitch, color] of [[lowHz, blue], [hz, coral]] as const) {
      const px = 44 + peakDrag.pixelsPerUnit * pitch;
      const py = 298 - height(pitch / 720);
      s.layer(.25 + .75 * ease(x, px - 15, px + 5), () => {
        s.halo(px, py, 55, color);
        s.line(px, py, px, 298, color, 3);
        s.dot(px, py, color, 5, true);
        s.text(px, 336, pitch + ' Hz', color, 22);
      });
    }
    s.layer(1 - ease(scan, .95, 1), () => {
      s.line(x, 144, x, 298, gold, 1.5, true);
      s.dot(x, 298 - height(scan), gold, 5, true);
    });
  });
};

// One surface changes viewing angle. Holding a pitch makes a ridge along
// time. A short burst makes a ridge across frequencies.
export const separation: Scene = (s, t, level) => {
  title(s, t, ['A landscape of sound', 'One note stretches across time',
    'One hit spans many pitches', 'Make room for your own drums']);
  const tilt = 1 - ease(t, .42, 1.18);
  const held = windowAt(t, 1.24, 1.91, .25);
  const hits = windowAt(t, 2.18, 2.88, .25);
  const crossing = windowAt(t, 2.6, 2.91, .14);
  const split = ease(t, 2.99, 3.55);
  const scan = linear(t, .02, 1);
  const sweep = linear(t, 1, 1.96);
  const pulse = linear(t, 2.06, 2.87);
  const beat = linear(t, 3.52, 3.98);
  const gain = level / 100;
  const depth = mix(221, 129, tilt);
  const x = (u: number, z: number) => 320 + (u - .5) * (495 - 56 * tilt) - 112 * tilt * (z - .5);
  const y = (u: number, z: number) => 192 + tilt * 45 + depth * (z - .5) + tilt * (u - .5) * 80;
  const heldAmplitude = (u: number) => ease(u, .03, .12) * (1 - ease(u, .87, .96)) *
    (.91 + .09 * Math.sin(13 * u));
  const burst = (u: number) => {
    const dt = (u % .25) - .125;
    return Math.exp(-Math.abs(dt) * (dt < 0 ? 126 : 42)) * gain;
  };
  s.halo(265, 193, 242, blue);
  s.halo(456, 160, 182, coral);
  s.layer(1 - split, () => {
    for (let k = 0; k <= 8; k++) {
      const u = k / 8;
      s.line(x(u, 0), y(u, 0), x(u, 1), y(u, 1), grid, 1);
    }
    for (let row = 0; row <= 24; row++) {
      const z = row / 24;
      const strength = Math.exp(-Math.abs(row - 10) * 1.5) + .42 * Math.exp(-Math.abs(row - 4) * 1.7);
      const path = [];
      const flashes = [];
      for (let k = 0; k <= 144; k++) {
        const u = k / 144;
        const hit = burst(u) * (1 - held * .65);
        const note = strength * heldAmplitude(u) * (1 - hits * .95 * (1 - crossing));
        const h = (hit * 75 + note * 66) * tilt;
        const px = x(u, z);
        const py = y(u, z) - h;
        path.push([px, py]);
        if (hit > .045) flashes.push([px, py, hit]);
      }
      s.polyline(path, strength > .3 && (hits < .6 || crossing > .5) ? blue : '#445775', strength > .3 ? 2.6 : 1);
      for (const [px, py, intensity] of flashes) {
        const both = strength > .3 && intensity > .32 && (hits < .5 || crossing > .5);
        s.dot(px, py, both ? gold : coral, intensity * 3.2);
      }
    }
    s.layer(1 - ease(t, .86, 1), () => {
      s.line(x(scan, 0), y(scan, 0), x(scan, 1), y(scan, 1), white, 1.6);
      s.dot(x(scan, 0), y(scan, 0), white, 4, true);
    });
    s.layer(held, () => {
      const end = x(.04 + .92 * sweep, 10 / 24);
      const row = y(0, 10 / 24);
      s.line(95, row, end, row, blue, 5);
      s.dot(end, row, white, 6, true);
      s.text(319, 245, 'Steady pitch', blue, 26);
    });
    s.layer(hits, () => {
      for (let k = 0; k < 4; k++) {
        const px = x(.125 + k * .25, 0);
        const length = ease(pulse * 4, k, k + .9);
        s.layer(gain, () => {
          s.line(px, 302, px, 302 - length * 220, coral, 4);
          s.dot(px, 302 - length * 220, white, 5, true);
        });
      }
    });
    s.layer(crossing * gain, () => {
      const px = x(.375, 10 / 24);
      const py = y(.375, 10 / 24);
      s.dot(px, py, gold, 6, true);
      s.arc(px, py, 18 + 3 * Math.sin(t * tau * 4), gold, 2.5);
      s.line(px + 18, py + 15, px + 49, py + 52, gold, 2);
      s.box(px + 37, py + 50, 160, 37, '#101a2a');
      s.text(px + 117, py + 68, 'Both sounds', gold, 22);
    });
    s.text(320, 352, tilt > .5 ? 'Height shows strength' : 'Time  →', muted, 22);
    s.layer(1 - tilt, () => {
      s.arrow(46, 296, 46, 86, muted);
      s.place(22, 191, 1, -Math.PI / 2, () => s.text(0, 0, 'Pitch', muted, 20));
    });
  });
  s.layer(split, () => {
    const top = mix(173, 133, split);
    const bottom = mix(193, 269, split);
    s.line(55, top, 585, top, grid);
    s.line(55, bottom, 585, bottom, grid);
    s.text(320, top - 55, 'Held note', blue, 22);
    s.text(320, bottom + 62, 'Drums  ·  ' + Math.round(level) + '%', coral, 22);
    s.curve(55, top, 530, u => mix(0, Math.sin(tau * 14 * u) * heldAmplitude(u) * 32, split), blue);
    s.curve(55, bottom, 530, u => 55 * burst(u) * Math.cos(tau * 45 * (u - .125)), coral);
    for (let k = 0; k < 4; k++) {
      const px = 55 + 530 * (.125 + k * .25);
      const dt = Math.abs(beat - .125 - k * .25);
      s.layer(gain * Math.exp(-dt * 23), () => {
        s.halo(px, bottom, 61, coral);
        s.arc(px, bottom, 21 + dt * 180, coral, 2);
      });
    }
    const px = 55 + 530 * beat;
    s.line(px, 90, px, 305, white + '88', 1.5, true);
    s.dot(px, top - 32 * Math.sin(tau * 14 * beat) * heldAmplitude(beat), white, 4, true);
  });
};
