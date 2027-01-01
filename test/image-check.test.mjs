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

test("rejects images that are clearly not a retina", () => {
  assert.equal(checkFundusImage(image((x, y) => (y < 40 ? [90, 150, 255] : [50, 160, 50]))), "not-retina");
  assert.equal(checkFundusImage(image((x, y) => [10, 60 + y, 120 + y * 2])), "not-retina");
  assert.equal(checkFundusImage(image((x) => [x * 4, x * 4, x * 4])), "not-retina");
});

test("flags images with only some retina-like colours", () => {
  assert.equal(checkFundusImage(image((x) => (x < 26 ? [190, 90, 40] : [40, 60, 90]))), "unusual");
});

test("accepts an orange disc on a black border", () => {
  const disc = image((x, y) => {
    const d = Math.hypot(x - 32, y - 32);
    return d < 30 ? [200 - d * 2, 95 - d, 45] : [0, 0, 0];
  });
  assert.equal(checkFundusImage(disc), "ok");
});
