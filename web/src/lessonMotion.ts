// A frame is a pure function of lesson time and the experiment setting.
// Work in 640 × 384 logical pixels so strokes and labels scale together.
export type Scene = (stage: Stage, time: number, value: number) => void;
export const chapterSeconds = 12;
export const white = '#f5f3ea';
export const muted = '#aebdd0';
export const blue = '#64d9ff';
export const coral = '#ff9179';
export const gold = '#ffda73';
export const mint = '#72edb4';
export const violet = '#c4a2ff';
export const ink = '#0b1221';
export const grid = '#304052';
export const tau = Math.PI * 2;

export function mix(a: number, b: number, amount: number): number {
  return a + (b - a) * amount;
}

export function linear(t: number, start: number, end: number): number {
  return Math.min(1, Math.max(0, (t - start) / (end - start)));
}

export function ease(t: number, start: number, end: number): number {
  const u = linear(t, start, end);
  return u * u * (3 - 2 * u);
}

// Fade a label out before its replacement moves into the same space.
export function windowAt(t: number, start: number, end: number, fade = .09): number {
  return ease(t, start - fade, start) - ease(t, end, end + fade);
}

export function title(s: Stage, t: number, lines: string[]): void {
  const i = Math.min(Math.floor(t), lines.length - 1);
  const opacity = windowAt(t, i === 0 ? 0 : i + .06, i === lines.length - 1 ? 4 : i + .94, .06);
  s.layer(opacity, () => s.text(320, 37 + 6 * (1 - opacity), lines[i], white, 33));
}

export class Stage {
  constructor(private readonly p: CanvasRenderingContext2D) {}

  resize(displayWidth: number): void {
    const p = this.p;
    const width = Math.round(displayWidth * Math.min(2, window.devicePixelRatio || 1));
    p.canvas.width = width;
    p.canvas.height = Math.round(width * .6);
    p.setTransform(width / 640, 0, 0, p.canvas.height / 384, 0, 0);
    p.lineCap = 'round';
    p.lineJoin = 'round';
    p.textBaseline = 'middle';
  }

  clear(): void {
    this.p.clearRect(0, 0, 640, 384);
  }

  place(x: number, y: number, scale: number, angle: number, paint: () => void): void {
    if (scale <= 0) return;
    this.p.save();
    this.p.translate(x, y);
    this.p.scale(scale, scale);
    this.p.rotate(angle);
    paint();
    this.p.restore();
  }

  halo(x: number, y: number, radius: number, color: string): void {
    const p = this.p;
    const gradient = p.createRadialGradient(x, y, 0, x, y, radius);
    gradient.addColorStop(0, color + '35');
    gradient.addColorStop(.5, color + '10');
    gradient.addColorStop(1, color + '00');
    p.fillStyle = gradient;
    p.fillRect(x - radius, y - radius, radius * 2, radius * 2);
  }

  arc(x: number, y: number, radius: number, color: string, width = 2,
      start = 0, sweep = tau): void {
    this.p.beginPath();
    this.p.arc(x, y, radius, start, start + sweep);
    this.p.strokeStyle = color;
    this.p.lineWidth = width;
    this.p.stroke();
  }

  polyline(points: number[][], color: string, width = 2): void {
    const p = this.p;
    p.strokeStyle = color;
    p.lineWidth = width;
    p.beginPath();
    for (const [x, y] of points) p.lineTo(x, y);
    p.stroke();
  }

  layer(opacity: number, paint: () => void): void {
    if (opacity <= 0) return;
    this.p.save();
    this.p.globalAlpha *= Math.min(1, opacity);
    paint();
    this.p.restore();
  }

  text(x: number, y: number, value: string, color = white, size = 22,
       align: CanvasTextAlign = 'center'): void {
    const p = this.p;
    p.fillStyle = color;
    p.textAlign = align;
    p.font = size >= 28 ? 'italic ' + size + 'px Georgia, serif' :
      '500 ' + size + 'px "Segoe UI", sans-serif';
    p.fillText(value, x, y);
  }

  line(x: number, y: number, endX: number, endY: number, color = grid,
       width = 1.5, dashed = false): void {
    const p = this.p;
    p.strokeStyle = color;
    p.lineWidth = width;
    if (dashed) p.setLineDash([5, 7]);
    p.beginPath();
    p.moveTo(x, y);
    p.lineTo(endX, endY);
    p.stroke();
    if (dashed) p.setLineDash([]);
  }

  arrow(x: number, y: number, endX: number, endY: number, color: string): void {
    this.line(x, y, endX, endY, color, 2);
    const angle = Math.atan2(endY - y, endX - x);
    for (const side of [-.48, .48]) {
      this.line(endX, endY, endX - 10 * Math.cos(angle + side),
        endY - 10 * Math.sin(angle + side), color, 2);
    }
  }

  dot(x: number, y: number, color: string, radius = 5, glow = false): void {
    if (glow) {
      this.p.shadowBlur = 20;
      this.p.shadowColor = color;
    }
    this.p.fillStyle = color;
    this.p.beginPath();
    this.p.arc(x, y, radius, 0, tau);
    this.p.fill();
    if (glow) this.p.shadowBlur = 0;
  }

  box(x: number, y: number, w: number, h: number, color: string, radius = 6): void {
    this.p.fillStyle = color;
    this.p.beginPath();
    this.p.roundRect(x, y, w, h, radius);
    this.p.fill();
  }

  path(d: string, color: string, width = 2.5): void {
    this.p.strokeStyle = color;
    this.p.lineWidth = width;
    this.p.stroke(new Path2D(d));
  }

  // Reveal the curve left to right without stretching its earlier samples.
  curve(x: number, y: number, width: number, fn: (u: number) => number,
        color: string, progress = 1, stroke = 3): void {
    const p = this.p;
    p.lineWidth = stroke;
    p.strokeStyle = color;
    p.beginPath();
    const count = Math.ceil(width * progress);
    for (let i = 0; i <= count; i++) {
      const u = Math.min(i / width, progress);
      p.lineTo(x + u * width, y - fn(u));
    }
    p.stroke();
  }

  // Mark the exact interval a label describes.
  bracket(left: number, right: number, y: number, label: string, color: string): void {
    this.line(left, y, right, y, color, 2);
    for (const x of [left, right]) this.line(x, y - 5, x, y + 5, color, 2);
    this.text((left + right) / 2, y - 22, label, color);
  }
}
