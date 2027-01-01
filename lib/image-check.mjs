// Cheap sanity check before the model runs. The classifier always picks one of
// its five stages, so without this a blank image can come back as "healthy".
// Colour heuristic only: it cannot prove that an image is a retina.

const DARK = 25; // pixels below this are treated as the black border
const MIN_LIT = 0.2;
const MIN_CONTRAST = 6;
const MIN_WARM = 0.25; // below this the image is clearly not a colour retinal photo
const TYPICAL_WARM = 0.6;

/**
 * @param {Uint8ClampedArray | number[]} rgba pixel data as returned by getImageData
 * @returns {"ok" | "blank" | "not-retina" | "unusual"}
 */
export function checkFundusImage(rgba) {
  const total = rgba.length / 4;
  if (total === 0) return "blank";

  let lit = 0;
  let warm = 0;
  let sum = 0;
  let sumSquares = 0;

  for (let i = 0; i < rgba.length; i += 4) {
    const r = rgba[i];
    const g = rgba[i + 1];
    const b = rgba[i + 2];
    const grey = (r + g + b) / 3;
    sum += grey;
    sumSquares += grey * grey;
    if (Math.max(r, g, b) < DARK) continue;
    lit++;
    if (r > b * 1.2 && r >= g * 0.95) warm++;
  }

  const mean = sum / total;
  const contrast = Math.sqrt(Math.max(0, sumSquares / total - mean * mean));

  if (lit / total < MIN_LIT || contrast < MIN_CONTRAST) return "blank";
  if (warm / lit < MIN_WARM) return "not-retina";
  if (warm / lit < TYPICAL_WARM) return "unusual";
  return "ok";
}
