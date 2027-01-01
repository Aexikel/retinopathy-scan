// Loaded on demand, so the page is usable before TensorFlow.js has arrived.
import * as tf from "@tensorflow/tfjs-core";
import { loadGraphModel } from "@tensorflow/tfjs-converter";
import "@tensorflow/tfjs-backend-webgl";

const MODEL_URL = "/model-v2/model.json";
const INPUT_SIZE = 224;
const IMAGE_HEIGHT = 256;

async function chooseBackend() {
  // Lets layers share GPU programs: 128 to compile instead of 418.
  tf.env().set("WEBGL_USE_SHAPES_UNIFORMS", true);
  if (await tf.setBackend("webgl").catch(() => false)) return;
  await import("@tensorflow/tfjs-backend-cpu");
  await tf.setBackend("cpu");
}

// The first run compiles the GPU programs. Starting them all together and
// waiting for them in the background keeps the page responsive.
async function warmUp(model) {
  const input = tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3]);
  if (tf.getBackend() === "webgl") {
    tf.env().set("ENGINE_COMPILE_ONLY", true);
    try {
      tf.dispose(model.predict(input));
    } finally {
      tf.env().set("ENGINE_COMPILE_ONLY", false);
    }
    await tf.backend().checkCompileCompletionAsync();
    tf.backend().getUniformLocations();
  }
  const output = model.predict(input);
  await output.data();
  tf.dispose([input, output]);
}

// TensorFlow.js reads an <img> at its size on screen, so a layout change would
// change the scores. Drawing it at a fixed height keeps them the same everywhere.
function toFixedSize(source) {
  if (!(source instanceof HTMLImageElement)) return source;
  const canvas = document.createElement("canvas");
  canvas.height = IMAGE_HEIGHT;
  canvas.width = Math.max(1, Math.round((IMAGE_HEIGHT * source.naturalWidth) / source.naturalHeight));
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

/** @returns {Promise<(source: HTMLImageElement | HTMLVideoElement) => Promise<number[]>>} */
export async function loadClassifier({ onDownload, onPrepare }) {
  await chooseBackend();
  const model = await loadGraphModel(MODEL_URL, { onProgress: onDownload });
  onPrepare();
  await warmUp(model);

  return async function classify(source) {
    const output = tf.tidy(() => {
      const pixels = tf.browser.fromPixels(toFixedSize(source));
      const resized = tf.image.resizeNearestNeighbor(pixels, [INPUT_SIZE, INPUT_SIZE]);
      return model.predict(tf.expandDims(tf.div(tf.cast(resized, "float32"), 255)));
    });
    const scores = Array.from(await output.data());
    output.dispose();
    return scores;
  };
}
