// Each event is anchored to an action in the film, in seconds.
import { rate, Signals } from '../src/lessonSounds.ts';

export { rate };

function ease(t, a, b) {
  const u = Math.min(1, Math.max(0, (t - a) / (b - a)));
  return u * u * (3 - 2 * u);
}

const examples = {
  tour(s) {
    // Heard together, then in isolation. The cursor starts traversing the
    // expanded wave at 13.8 s, and the vocal fader reaches zero at 20 s.
    s.vowel(.25, 2.5, 196);
    s.hit(.46);
    s.hit(2.27);
    s.vowel(3.26, 2.22, 196);
    s.hit(4.8);
    s.vowel(6.15, 2.68, 196);
    s.hit(9.25);
    s.hit(10.88);
    s.vowel(12.36, 3.94, 196);
    s.vowel(16.53, 2.95, 196, .12);
    for (const time of [13.95, 16.17, 18.39, 20.61, 22.83]) s.hit(time);
    // The worked example names three isolated notes, C4, E4 and G4.
    [261.63, 329.63, 392].forEach((hz, i) => {
      s.vowel(24.7 + 2.04 * i, 1.7, hz, .12);
      s.pluck(31 + i * 1.72, 1.4, hz);
      s.pluck(40.37 + i * 2.4, 2.05, hz);
    });
    s.hit(37.4, .22);
    s.hit(39.05, .22);
  },
  frequencies(s) {
    s.tone(.24, 2, 220);
    s.tone(3.2, 2, 440);
    s.tone(6.12, 1.68, 220);
    s.tone(8.86, 1.68, 440);
    s.tone(12.54, 2.7, 220);
    s.tone(14.21, 2.8, 440, .085);
    for (const time of [18.24, 21.3, 24.6]) {
      s.tone(time, 1.78, 220);
      s.tone(time, 1.78, 440, .085);
    }
    // Probe converges on the low tone. Listen to their beating settle.
    s.tone(28.8, 5.85, t => 165 + 55 * ease(t, 0, 4.08), .089);
    s.tone(28.8, 5.85, 220, .089);
    s.tone(38.12, 1.14, 220);
    s.tone(39.7, 1.11, 440, .085);
    s.tone(41.6, 5.88, 220);
    s.tone(41.6, 5.88, t => 440 + 220 * ease(t, .9, 3.9), .085);
  },
  stems(s) {
    for (const time of [.3, 6.18, 12.18, 18.16, 29.72, 36.37, 42.22]) {
      s.tone(time, 5.32, 293.66, .097);
      s.tone(time, 5.32, 587.32, .043);
    }
    for (const time of [1.71, 4.65, 7.59, 10.53, 24.8, 27.21, 29.65, 32.08, 37.1, 39.8]) s.hit(time);
    for (const time of [42.93, 44.31, 45.69, 47.07]) s.hit(time, .4 * (1 - ease(time, 43, 45.5)));
  },
  notes(s) {
    const pitches = [261.63, 329.63, 392, 293.66];
    // Follow each trace, including the different lengths of C and E.
    [1.02, 3.05, 6.44, 8.52].forEach((onset, i) => s.pluck(onset, [1.42, 2.38, 1.55, 1.88][i], pitches[i]));
    s.pluck(14.23, 1.42, pitches[0]);
    s.pluck(17.42, 2.38, pitches[1]);
    s.pluck(21, 1.42, pitches[0]);
    for (let i = 0; i < 4; i++) {
      s.hit(24.28 + 1.44 * i, .23);
      s.hit(31.04 + 1.2 * i, .19);
      s.pluck(38.03 + 2.52 * i, 2.1, pitches[i]);
    }
  },
  training(s) {
    // Illustrate the loss curve by progressively reducing interference.
    s.vowel(.3, 3.9, 196);
    s.hiss(.3, 3.9, .19);
    s.vowel(5.22, 2.3, 196);
    s.vowel(8.41, 2.55, 196, .05);
    s.hiss(8.41, 2.55, .28);
    for (const [index, t] of [13.26, 18.25, 25.23, 27.23, 29.21, 31.21, 33.22].entries()) {
      s.hit(t, .17);
      s.vowel(t + .07, index < 2 ? 3.5 : 1.37, 196, .14);
      s.hiss(t + .07, index < 2 ? 3.5 : 1.37, .31 * .5 ** index);
    }
    s.vowel(36.8, 3.15, 233);
    s.hiss(36.8, 3.15, .21);
    s.vowel(42.35, 3.6, 233);
  },
  recognition(s) {
    const landmarks = [430, 775, 521, 944, 573];
    s.hiss(.05, 10.6, .17);
    landmarks.forEach((hz, i) => {
      s.tone([2.5, 3.56, 5.08, 6.36, 7.72][i], .36, hz, .12);
      s.tone(12.6 + i * 1.46, .29, hz, .1);
    });
    // Repeat the same pair with an unchanged time gap in two places.
    for (const start of [20.1, 24.3, 27.3, 33.54]) {
      s.tone(start, .47, 430);
      s.tone(start + 1.14, .47, 775);
    }
    s.hiss(29.9, 2.93, .11);
    for (const time of [40.85, 42.05, 43.25, 44.45]) s.hit(time, .15);
    s.tone(46.47, .85, 430);
    s.tone(46.47, .85, 775, .06);
  },
};

export function samples(id) {
  const s = new Signals(48);
  examples[id](s);
  return s.pcm;
}
