// Halves the download size of a TensorFlow.js graph model by storing its
// float32 weights as float16. TensorFlow.js turns them back into float32 on load.
// Usage (Node 24+): node scripts/to-float16.mjs <model folder> <output folder>
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

const SHARD_BYTES = 4 * 1024 * 1024;
const [source, target] = process.argv.slice(2);
if (!source || !target) throw new Error("Usage: to-float16.mjs <model folder> <output folder>");

const model = JSON.parse(await readFile(path.join(source, "model.json"), "utf8"));
await mkdir(target, { recursive: true });

for (const [g, group] of model.weightsManifest.entries()) {
  const input = Buffer.concat(await Promise.all(group.paths.map((p) => readFile(path.join(source, p)))));
  const parts = [];
  let offset = 0;

  for (const weight of group.weights) {
    if (weight.quantization) throw new Error(`${weight.name} is already quantized`);
    if (!["float32", "int32"].includes(weight.dtype)) throw new Error(`Unsupported dtype ${weight.dtype}`);
    const bytes = weight.shape.reduce((a, b) => a * b, 1) * 4;
    const raw = input.subarray(offset, offset + bytes);
    offset += bytes;

    if (weight.dtype === "int32") {
      parts.push(raw);
      continue;
    }
    const values = new Float32Array(new Uint8Array(raw).buffer);
    const half = new Float16Array(values);
    if (half.some((v, i) => Number.isFinite(values[i]) && !Number.isFinite(v))) {
      throw new Error(`${weight.name} does not fit in float16`);
    }
    weight.quantization = { dtype: "float16", original_dtype: "float32" };
    parts.push(Buffer.from(half.buffer));
  }
  if (offset !== input.length) throw new Error("Weight files do not match the manifest");

  const output = Buffer.concat(parts);
  const count = Math.ceil(output.length / SHARD_BYTES);
  group.paths = Array.from({ length: count }, (_, i) => `group${g + 1}-shard${i + 1}of${count}.bin`);
  await Promise.all(
    group.paths.map((p, i) => writeFile(path.join(target, p), output.subarray(i * SHARD_BYTES, (i + 1) * SHARD_BYTES)))
  );
}
await writeFile(path.join(target, "model.json"), JSON.stringify(model));
