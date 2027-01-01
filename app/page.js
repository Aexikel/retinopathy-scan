"use client";
import { useEffect, useRef, useState } from "react";
import { checkFundusImage } from "../lib/image-check.mjs";

const CHECK_SIZE = 128;
const LOW_CONFIDENCE = 0.6;

// Order matches the model's output classes.
const STAGES = [
  { name: "No diabetic retinopathy", color: "bg-emerald-500", risk: "Low", desc: "No visible signs of retinopathy." },
  { name: "Mild NPDR", color: "bg-yellow-400", risk: "Moderate", desc: "Microaneurysms only: small bulges in the blood vessels." },
  { name: "Moderate NPDR", color: "bg-orange-500", risk: "Elevated", desc: "Blood vessels that nourish the retina may swell and distort." },
  { name: "Severe NPDR", color: "bg-red-600", risk: "High", desc: "Many blood vessels are blocked, cutting blood supply to the retina." },
  { name: "Proliferative DR", color: "bg-red-900", risk: "Critical", desc: "Fragile new blood vessels grow in the retina." },
];

const percent = (value) => `${(value * 100).toFixed(1)}%`;

function checkSource(source) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = CHECK_SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, CHECK_SIZE, CHECK_SIZE);
  return checkFundusImage(ctx.getImageData(0, 0, CHECK_SIZE, CHECK_SIZE).data);
}

function Tab({ active, ...props }) {
  return (
    <button
      aria-pressed={active}
      className={`rounded-lg px-4 py-1.5 text-sm font-medium transition-colors ${
        active ? "bg-white text-stone-900 shadow-sm" : "text-stone-600 hover:text-stone-900"
      }`}
      {...props}
    />
  );
}

function StageRow({ stage, score, isTop }) {
  const scored = score !== undefined;
  return (
    <li className="border-t border-stone-200 py-4">
      <div className="flex items-baseline justify-between gap-4">
        <h3 className="font-semibold">{stage.name}</h3>
        <span className={`text-sm tabular-nums ${isTop ? "font-semibold" : "text-stone-600"}`}>
          {scored ? percent(score) : `${stage.risk} risk`}
        </span>
      </div>
      <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-stone-200">
        <div
          className={`h-full origin-left rounded-full transition-transform duration-500 motion-reduce:transition-none ${stage.color}`}
          style={{ transform: `scaleX(${scored ? score : 0})` }}
        />
      </div>
      <p className="mt-2 text-sm text-stone-600">
        {stage.desc}
        {scored && ` ${stage.risk} risk.`}
      </p>
    </li>
  );
}

export default function Home() {
  const [classifier, setClassifier] = useState(null);
  const [loading, setLoading] = useState({ text: "Downloading the model", progress: 0 });
  const [mode, setMode] = useState("upload");
  const [previewUrl, setPreviewUrl] = useState(null);
  const [scores, setScores] = useState(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState(null);
  const [needsConfirm, setNeedsConfirm] = useState(false);
  const [unreliable, setUnreliable] = useState(false);

  const videoRef = useRef(null);
  const imgRef = useRef(null);
  const fileRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const { loadClassifier } = await import("../lib/model");
        if (cancelled) return;
        const classify = await loadClassifier({
          onDownload: (progress) => !cancelled && setLoading({ text: "Downloading the model", progress }),
          onPrepare: () => !cancelled && setLoading({ text: "Preparing the model. The first visit takes longest." }),
        });
        if (cancelled) return;
        setClassifier(() => classify);
        setLoading(null);
      } catch (err) {
        console.error(err);
        if (!cancelled) setLoading({ text: "The model could not be loaded. Check your connection and reload the page." });
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (mode !== "camera") return;
    let cancelled = false;
    let stream;
    async function start() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
        if (cancelled) stream.getTracks().forEach((track) => track.stop());
        else videoRef.current.srcObject = stream;
      } catch {
        if (!cancelled) setError("The camera could not be opened. Allow camera access or upload an image instead.");
      }
    }
    start();
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, [mode]);

  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl]);

  const reset = () => {
    setScores(null);
    setError(null);
    setNeedsConfirm(false);
    setUnreliable(false);
  };

  const switchMode = (next) => {
    if (next === mode) return;
    reset();
    setPreviewUrl(null);
    setMode(next);
  };

  const openFile = (file) => {
    if (!file || busy) return;
    reset();
    if (!file.type.startsWith("image/")) {
      setError("Choose a PNG or JPG image.");
      return;
    }
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleInput = (e) => {
    openFile(e.target.files[0]);
    e.target.value = ""; // lets the same file be picked again
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    openFile(e.dataTransfer.files[0]);
  };

  const runAnalysis = async (confirmed) => {
    const source = mode === "camera" ? videoRef.current : imgRef.current;
    reset();
    if (!(source?.videoWidth || source?.naturalWidth)) {
      setError(mode === "camera" ? "The camera is not ready yet." : "This file could not be read as an image.");
      return;
    }
    const check = checkSource(source);
    if (check === "blank") {
      setError("This image is blank or too dark to analyse.");
      return;
    }
    if (check === "not-retina") {
      setError("This is not a colour retinal photo, so it was not analysed.");
      return;
    }
    if (check === "unusual" && !confirmed) {
      setNeedsConfirm(true);
      return;
    }
    setUnreliable(check === "unusual");
    setBusy(true);
    try {
      setScores(await classifier(source));
    } catch (err) {
      console.error(err);
      setError("The analysis failed. Try another image.");
    } finally {
      setBusy(false);
    }
  };

  const top = scores ? scores.indexOf(Math.max(...scores)) : -1;

  return (
    <div className="mx-auto max-w-6xl px-5 py-8 sm:px-8 sm:py-12">
      <header className="mb-8">
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Retinopathy Scan</h1>
          <a
            href="https://github.com/Aexikel/retinopathy-scan"
            className="text-sm font-medium text-teal-800 underline underline-offset-4 hover:text-teal-600"
          >
            Source code on GitHub
          </a>
        </div>
        <p className="mt-3 max-w-2xl text-lg text-stone-600">
          Estimates the stage of diabetic retinopathy from a retinal photo. The model runs in your browser, so your image
          never leaves your device.
        </p>
        <p className="mt-4 text-sm text-stone-700">
          <strong className="font-semibold text-amber-800">Student project, not a medical device.</strong> Do not use the
          result for health decisions. See an eye doctor for a diagnosis.
        </p>
      </header>

      <main className="grid items-start gap-8 lg:grid-cols-2 lg:gap-12">
        <section aria-label="Image">
          <div className="mb-3 inline-flex gap-1 rounded-xl bg-stone-200/70 p-1">
            <Tab active={mode === "upload"} disabled={busy} onClick={() => switchMode("upload")}>
              Upload image
            </Tab>
            <Tab active={mode === "camera"} disabled={busy} onClick={() => switchMode("camera")}>
              Camera
            </Tab>
          </div>

          <div className="relative h-80 overflow-hidden rounded-2xl bg-stone-950 sm:h-[26rem]">
            {mode === "camera" ? (
              <video ref={videoRef} autoPlay playsInline muted className="h-full w-full object-contain" />
            ) : (
              <button
                onClick={() => fileRef.current.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
                disabled={busy}
                aria-label={previewUrl ? "Choose another image" : undefined}
                className={`group flex h-full w-full flex-col items-center justify-center rounded-2xl border-2 text-stone-300 transition-colors -outline-offset-4 ${
                  dragging ? "border-teal-400 bg-teal-950" : "border-transparent hover:bg-stone-900"
                }`}
              >
                {previewUrl ? (
                  <>
                    {/* eslint-disable-next-line @next/next/no-img-element -- local blob URL, nothing to optimise */}
                    <img ref={imgRef} src={previewUrl} alt="Selected retinal photo" className="h-full w-full object-contain" />
                    <span className="absolute bottom-3 rounded-lg bg-stone-950/80 px-3 py-1.5 text-sm text-white">
                      Choose another image
                    </span>
                  </>
                ) : (
                  <>
                    <span className="mb-5 size-20 rounded-full border border-stone-600 bg-[radial-gradient(circle_at_68%_46%,#fcd9a0_0_9%,transparent_10%),radial-gradient(circle,#b4562a,#5d2210)]" />
                    <span className="text-lg font-medium text-white">Choose a retinal photo</span>
                    <span className="mt-1 text-sm text-stone-400">or drop a PNG or JPG here</span>
                  </>
                )}
              </button>
            )}
            <input ref={fileRef} type="file" accept="image/png,image/jpeg" onChange={handleInput} aria-label="Retinal photo" hidden />
          </div>

          <button
            onClick={() => runAnalysis(false)}
            disabled={!classifier || busy || (mode === "upload" && !previewUrl)}
            className="mt-4 w-full rounded-xl bg-teal-700 py-3.5 font-semibold text-white transition-colors hover:bg-teal-800 disabled:bg-stone-200 disabled:text-stone-500"
          >
            {busy ? "Analysing…" : "Run analysis"}
          </button>

          <div aria-live="polite" className="mt-3 min-h-12 text-sm">
            {loading && (
              <div className="text-stone-600">
                <p>{loading.text}</p>
                {loading.progress !== undefined && (
                  <progress value={loading.progress} aria-label="Model download" className="mt-2 h-1.5 w-full accent-teal-700" />
                )}
              </div>
            )}
            {error && <p className="text-red-700">{error}</p>}
            {needsConfirm && (
              <p className="text-amber-800">
                This may not be a retinal photo. If it is not, the result will be meaningless.{" "}
                <button onClick={() => runAnalysis(true)} className="font-semibold underline underline-offset-2">
                  It is one, analyse it
                </button>
              </p>
            )}
          </div>
        </section>

        <section aria-label="Result">
          <div aria-live="polite" className="mb-6 min-h-20">
            <h2 className="text-sm font-medium text-stone-600">{!scores ? "What the model looks for" : unreliable ? "Unreliable prediction" : "Model prediction"}</h2>
            <p className="mt-1 text-2xl font-semibold tracking-tight">{scores ? STAGES[top].name : "Five stages, mildest first"}</p>
            {scores && unreliable && (
              <p className="mt-1 text-sm font-medium text-red-700">
                This image did not pass the retina check. Ignore the result unless it is a real retinal photo.
              </p>
            )}
            {scores && scores[top] < LOW_CONFIDENCE && (
              <p className="mt-1 text-sm text-amber-800">Low confidence: the model is not sure about this image.</p>
            )}
          </div>
          <ol>
            {STAGES.map((stage, i) => (
              <StageRow key={stage.name} stage={stage} score={scores?.[i]} isTop={i === top} />
            ))}
          </ol>
        </section>
      </main>
    </div>
  );
}
