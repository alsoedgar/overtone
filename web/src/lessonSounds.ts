// Short, synthetic signal demonstrations shared by the films and playground.
// All pitches are specified in Hz. No track or microphone input is used.
export const rate = 48000;
const tau = 2 * Math.PI;

export class Signals {
  readonly pcm: Float32Array;
  private seed = 1523;

  constructor(seconds: number) {
    this.pcm = new Float32Array(Math.round(rate * seconds));
  }

  private noise(): number {
    this.seed = (Math.imul(1664525, this.seed) + 1013904223) >>> 0;
    return this.seed / 2147483648 - 1;
  }

  private add(start: number, length: number, gain: number, fn: (time: number) => number,
              attack = .035, release = .12): void {
    const offset = Math.round(start * rate);
    const count = Math.min(this.pcm.length - offset, Math.round(length * rate));
    for (let i = 0; i < count; i++) {
      const time = i / rate;
      const envelope = Math.min(1, time / attack, (count - 1 - i) / (rate * release));
      this.pcm[offset + i] += gain * envelope * fn(time);
    }
  }

  tone(start: number, length: number, frequency: number | ((time: number) => number), gain = .13): void {
    let phase = 0;
    this.add(start, length, gain, t => {
      const hz = typeof frequency === 'number' ? frequency : frequency(t);
      phase += tau * hz / rate;
      return Math.sin(phase);
    });
  }

  // A short burst with a noisy attack and a quickly falling low resonance.
  hit(start: number, gain = .36): void {
    this.add(start, .54, gain, t => {
      const phase = tau * (82 * t + 3.8 * (1 - Math.exp(-32 * t)));
      return Math.sin(phase) * Math.exp(-9 * t) + this.noise() * .56 * Math.exp(-25 * t);
    }, .002, .045);
  }

  // A vowel-like sustained sound, with several harmonics and a small vibrato.
  vowel(start: number, length: number, hz: number, gain = .15): void {
    // Emphasize the harmonics near three broad vowel resonances.
    const weights = Array.from({ length: Math.floor(3500 / hz) }, (_, i) => {
      const f = hz * (i + 1);
      const band = (center: number, width: number) => Math.exp(-(((f - center) / width) ** 2));
      return .69 / (i + 1) + .48 * band(730, 160) + .27 * band(1160, 150) + .09 * band(2530, 240);
    });
    let p = 0;
    this.add(start, length, gain, t => {
      const vibrato = .007 * Math.sin(tau * t * 4.7) * Math.min(1, t * 3);
      p += tau * hz * (1 + vibrato - .045 * Math.exp(-17 * t) + .003 * Math.sin(t * 8)) / rate;
      let wave = this.noise() * .025;
      for (let i = 0; i < weights.length; i++) wave += weights[i] * Math.sin(p * (i + 1) + .67 * i);
      return wave * (.76 + .11 * Math.sin(t * 6) + .04 * Math.sin(t * 12));
    }, .12, .21);
  }

  // Higher string modes decay faster than the fundamental. A short
  // excitation at the bridge gives each isolated note a distinct attack.
  pluck(start: number, length: number, hz: number, gain = .2): void {
    const modes = Array.from({ length: 14 }, (_, i) => {
      const n = i + 1;
      return {
        omega: tau * hz * n * Math.sqrt(1 + .000045 * n ** 2),
        level: .78 * Math.sin(.23 * Math.PI * n) / n ** 1.18,
        decay: Math.exp(-(1.35 + .10 * n * n) / rate),
      };
    });
    this.add(start, length, gain, t => {
      let wave = .17 * this.noise() * Math.exp(-94 * t);
      for (const m of modes) {
        wave += m.level * Math.sin(m.omega * t + .09 * Math.sin(t * 24));
        m.level *= m.decay;
      }
      return wave * 1.65;
    }, .002);
  }

  // Low-pass noise makes the difference between clean and masked peaks audible.
  hiss(start: number, length: number, gain: number): void {
    let previous = 0;
    this.add(start, length, gain, () => {
      previous += .24 * (this.noise() - previous);
      return previous;
    }, .12, .25);
  }
}
