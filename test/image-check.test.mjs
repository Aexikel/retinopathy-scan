import assert from "node:assert/strict";
import test from "node:test";
import { checkFundusImage } from "../lib/image-check.mjs";

const SIZE = 64;

function image(pixel) {
  const data = [];
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) data.push(...pixel(x, y), 255);
  }
  return data;
}

test("rejects blank images", () => {
  assert.equal(checkFundusImage(image(() => [0, 0, 0])), "blank");
  assert.equal(checkFundusImage(image(() => [255, 255, 255])), "blank");
  assert.equal(checkFundusImage([]), "blank");
});

test("rejects an image that is almost entirely black", () => {
  assert.equal(checkFundusImage(image((x) => (x < 6 ? [200, 90, 40] : [0, 0, 0]))), "blank");
});

test("flags images without retina-like colours", () => {
  assert.equal(checkFundusImage(image((x, y) => (y < 40 ? [90, 150, 255] : [50, 160, 50]))), "unusual");
  assert.equal(checkFundusImage(image((x) => [x * 4, x * 4, x * 4])), "unusual");
});

test("accepts an orange disc on a black border", () => {
  const disc = image((x, y) => {
    const d = Math.hypot(x - 32, y - 32);
    return d < 30 ? [200 - d * 2, 95 - d, 45] : [0, 0, 0];
  });
  assert.equal(checkFundusImage(disc), "ok");
});
