import { drawFilm } from '../src/lessonFilm';
import { Stage } from '../src/lessonMotion';
import { lessons } from '../src/lessons';

const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: true })!;
const stage = new Stage(ctx);
stage.resize(1280);
const field = ctx.createRadialGradient(320, 135, 0, 320, 154, 400);
field.addColorStop(0, '#141f38');
field.addColorStop(1, '#070b13');
ctx.fillStyle = field;
ctx.fillRect(0, 0, 640, 384);
for (let x = 10; x < 640; x += 22) {
  for (let y = 10; y < 384; y += 22) stage.dot(x, y, '#9abdec21', .86);
}
const background = ctx.getImageData(0, 0, canvas.width, canvas.height);

export const films = lessons.map(({ id, steps }) => ({ id, steps }));

export function frame(index: number, seconds: number): string {
  ctx.putImageData(background, 0, 0);
  drawFilm(stage, lessons[index], seconds);
  return canvas.toDataURL('image/jpeg', .96).split(',')[1];
}

