# Retinopathy Scan

Estimates the stage of diabetic retinopathy from a photo of the retina. The neural network runs **entirely in the browser**, so the image never leaves the user's device and there is no backend to pay for.

**[Live demo](https://retinopathy-scan.vercel.app)**

![Retinopathy Scan home screen](docs/screenshot.jpg)

> **Student project, not a medical device.** Do not use it for health decisions.

## What it does

1. Downloads the model once, prepares it in the background, and keeps it cached for later visits.
2. Takes a PNG or JPG (click or drag and drop), or a camera frame.
3. Checks the image. Blank images and images that clearly are not a retina are rejected. Borderline ones need confirmation, and their result is marked as unreliable.
4. Shows the score for all five stages, and says so when the model is unsure.

| Class | Stage |
|---|---|
| 0 | No diabetic retinopathy |
| 1 | Mild NPDR |
| 2 | Moderate NPDR |
| 3 | Severe NPDR |
| 4 | Proliferative DR |

NPDR means non-proliferative diabetic retinopathy.

## The model

- DenseNet121 backbone, then a 256-unit dense layer and a 5-way softmax
- 7.2 million parameters, about 14 MB of weights stored as float16
- Input: 224 x 224 RGB, scaled to 0-1
- Trained in TensorFlow and converted to a TensorFlow.js graph model

## Why the image check exists

A softmax classifier always picks a class. Before the check was added, a completely black image came back as "No Diabetic Retinopathy, 54%". In a health tool, a false all-clear is the worst kind of mistake, so the app now refuses blank images and images without retina-like colours, such as a photo of the sea.

The check in [`lib/image-check.mjs`](lib/image-check.mjs) only looks at brightness, contrast and colour. Other orange or brown images can still get through.

## Performance

| | Before | After |
|---|---|---|
| JavaScript and CSS on first load (gzip) | 455 KB | 185 KB |
| Model download | 28 MB | 14 MB |
| First-time model preparation | 42 s, page frozen | 8 s, longest freeze 2.6 s |

Measured on one Mac with nothing in the GPU cache. Times vary by device.

- **Smaller model:** [`scripts/to-float16.mjs`](scripts/to-float16.mjs) stores the weights as float16. Across 60 generated images no prediction changed, and the largest score difference was 0.7 percentage points.
- **Fewer GPU programs:** sharing programs between layers cut them from 418 to 128, and they compile in parallel.
- **Loaded on demand:** TensorFlow.js arrives after the page is usable, with only the parts the app needs.
- **Same input everywhere:** TensorFlow.js reads an image at its on-screen size, so the layout could change the score. The app now draws every image at a fixed height first.

## Limitations

- Accuracy figures are not published here yet, so treat every prediction as unverified.
- Scores are sensitive to how an image is resized: a different browser resizing method moved one score by almost 6 points.
- The softmax score is not a calibrated probability.
- The "low confidence" cut-off of 60% is a display choice, not a tuned value.

## Run it locally

Needs Node.js 20.9 or later.

```bash
git clone https://github.com/Aexikel/retinopathy-scan.git
cd retinopathy-scan
npm install
npm run dev
```

Then open http://localhost:3000.

```bash
npm test       # image check tests
npm run lint
```

## Built with

Next.js, React, TensorFlow.js and Tailwind CSS. Hosted on Vercel.
