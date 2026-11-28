// Dog Spotter: on-device dog breed detection with TensorFlow.js + MobileNet (ImageNet).
// ImageNet contains ~118 dog breeds; we keep only those and re-normalise the scores.

const DOG_BREEDS = new Set([
  "chihuahua", "japanese spaniel", "maltese dog", "pekinese", "shih-tzu", "blenheim spaniel",
  "papillon", "toy terrier", "rhodesian ridgeback", "afghan hound", "basset", "beagle",
  "bloodhound", "bluetick", "black-and-tan coonhound", "walker hound", "english foxhound",
  "redbone", "borzoi", "irish wolfhound", "italian greyhound", "whippet", "ibizan hound",
  "norwegian elkhound", "otterhound", "saluki", "scottish deerhound", "weimaraner",
  "staffordshire bullterrier", "american staffordshire terrier", "bedlington terrier",
  "border terrier", "kerry blue terrier", "irish terrier", "norfolk terrier",
  "norwich terrier", "yorkshire terrier", "wire-haired fox terrier", "lakeland terrier",
  "sealyham terrier", "airedale", "cairn", "australian terrier", "dandie dinmont",
  "boston bull", "miniature schnauzer", "giant schnauzer", "standard schnauzer",
  "scotch terrier", "tibetan terrier", "silky terrier", "soft-coated wheaten terrier",
  "west highland white terrier", "lhasa", "flat-coated retriever", "curly-coated retriever",
  "golden retriever", "labrador retriever", "chesapeake bay retriever",
  "german short-haired pointer", "vizsla", "english setter", "irish setter", "gordon setter",
  "brittany spaniel", "clumber", "english springer", "welsh springer spaniel",
  "cocker spaniel", "sussex spaniel", "irish water spaniel", "kuvasz", "schipperke",
  "groenendael", "malinois", "briard", "kelpie", "komondor", "old english sheepdog",
  "shetland sheepdog", "collie", "border collie", "bouvier des flandres", "rottweiler",
  "german shepherd", "doberman", "miniature pinscher", "greater swiss mountain dog",
  "bernese mountain dog", "appenzeller", "entlebucher", "boxer", "bull mastiff",
  "tibetan mastiff", "french bulldog", "great dane", "saint bernard", "eskimo dog",
  "malamute", "siberian husky", "affenpinscher", "basenji", "pug", "leonberg",
  "newfoundland", "great pyrenees", "samoyed", "pomeranian", "chow", "keeshond",
  "brabancon griffon", "pembroke", "cardigan", "toy poodle", "miniature poodle",
  "standard poodle", "mexican hairless"
]);

// Minimum share of the model's confidence that must be "dog" to treat the picture as a dog.
const MIN_DOG_MASS = 0.15;

const $ = (id) => document.getElementById(id);
const video = $("video"), photo = $("photo"), placeholder = $("placeholder");
const startBtn = $("startBtn"), snapBtn = $("snapBtn"), againBtn = $("againBtn");
const rotateBtn = $("rotateBtn"), chooseBtn = $("chooseBtn");

// "Choose photo" is a real button so keyboard and screen-reader users can reach it.
chooseBtn.addEventListener("click", () => fileInput.click());
const fileInput = $("fileInput"), statusEl = $("status"), resultsEl = $("results");

let model = null;
let stream = null;
let liveFlipped = false;   // live camera view turned 180°
let photoCanvas = null;    // the picture currently shown/analysed (after any rotation)

function applyLiveFlip() {
  video.style.transform = liveFlipped ? "rotate(180deg)" : "none";
}

function rotateCanvas90(src) {
  const c = document.createElement("canvas");
  c.width = src.height;
  c.height = src.width;
  const ctx = c.getContext("2d");
  ctx.translate(c.width / 2, c.height / 2);
  ctx.rotate(Math.PI / 2);
  ctx.drawImage(src, -src.width / 2, -src.height / 2);
  return c;
}

function showCanvas(c) {
  photoCanvas = c;
  photo.src = c.toDataURL("image/jpeg", 0.9);
  photo.hidden = false;
  video.hidden = true;
  placeholder.hidden = true;
  rotateBtn.hidden = false;
}

function setStatus(text) { statusEl.textContent = text; }

function prettyName(raw) {
  // "Labrador retriever, ..." -> "Labrador retriever"; fix a few ImageNet oddities.
  const first = raw.split(",")[0].trim();
  const fixes = {
    "basset": "Basset hound", "boston bull": "Boston terrier", "cairn": "Cairn terrier",
    "lhasa": "Lhasa apso", "pembroke": "Pembroke Welsh corgi", "cardigan": "Cardigan Welsh corgi",
    "airedale": "Airedale terrier", "doberman": "Doberman pinscher", "chow": "Chow chow",
    "eskimo dog": "Eskimo dog / husky", "malinois": "Belgian malinois",
    "groenendael": "Belgian sheepdog", "kelpie": "Australian kelpie", "clumber": "Clumber spaniel",
    "english springer": "English springer spaniel", "entlebucher": "Entlebucher mountain dog",
    "toy terrier": "Toy terrier", "bull mastiff": "Bullmastiff"
  };
  return fixes[first.toLowerCase()] || (first.charAt(0).toUpperCase() + first.slice(1));
}

async function loadModel() {
  try {
    await tf.ready();
    model = await mobilenet.load({ version: 2, alpha: 1.0 });
    setStatus("Ready! Point the camera at a dog.");
  } catch (err) {
    console.error(err);
    setStatus("Could not load the model. Check your internet connection and reload.");
  }
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    photo.hidden = true;
    video.hidden = false;
    applyLiveFlip();
    placeholder.hidden = true;
    startBtn.hidden = true;
    snapBtn.hidden = false;
    againBtn.hidden = true;
    rotateBtn.hidden = false;
    resultsEl.innerHTML = "";
  } catch (err) {
    console.error(err);
    setStatus("Camera not available. Allow camera access, or use “Choose photo”.");
  }
}

function stopCamera() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.srcObject = null;
}

async function classify(source) {
  if (!model) { setStatus("Still loading the model, one moment…"); return; }
  setStatus("Thinking…");
  snapBtn.disabled = true;
  try {
    // Ask for all 1000 classes so we can keep only the dogs.
    const preds = await model.classify(source, 1000);
    let dogMass = 0;
    const dogs = [];
    for (const p of preds) {
      const key = p.className.split(",")[0].trim().toLowerCase();
      if (DOG_BREEDS.has(key)) {
        dogMass += p.probability;
        dogs.push({ name: prettyName(p.className), p: p.probability });
      }
    }
    renderResults(dogs, dogMass, preds[0]);
  } catch (err) {
    console.error(err);
    setStatus("Something went wrong. Please try again.");
  } finally {
    snapBtn.disabled = false;
  }
}

function renderResults(dogs, dogMass, topOverall) {
  resultsEl.innerHTML = "";
  if (dogMass < MIN_DOG_MASS || dogs.length === 0) {
    const guess = topOverall ? prettyName(topOverall.className).toLowerCase() : "something";
    resultsEl.innerHTML = `<div class="note">Hmm, I don't see a dog here. It looks more like <b>${guess}</b>. Try again with the dog filling more of the picture.</div>`;
    setStatus("No dog found");
    return;
  }
  dogs.sort((a, b) => b.p - a.p);
  const top = dogs.slice(0, 3);
  // Re-normalise across the dog classes so scores are "which breed, given it's a dog".
  const total = dogs.reduce((s, d) => s + d.p, 0);
  top.forEach((d, i) => {
    const pct = Math.round((d.p / total) * 100);
    const el = document.createElement("div");
    el.className = "result" + (i === 0 ? " top" : "");
    el.innerHTML = `<div class="row"><span>${i === 0 ? '<span aria-hidden="true">💖</span> ' : ""}${d.name}</span><span>${pct}%</span></div>
      <div class="bar"><span style="width:${pct}%"></span></div>`;
    resultsEl.appendChild(el);
  });
  setStatus(`Looks like a ${top[0].name}!`);
}

function snapshot() {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  if (liveFlipped) {
    ctx.translate(canvas.width, canvas.height);
    ctx.rotate(Math.PI);
  }
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas;
}

startBtn.addEventListener("click", startCamera);

snapBtn.addEventListener("click", async () => {
  const frame = snapshot();
  showCanvas(frame);
  stopCamera();
  snapBtn.hidden = true;
  againBtn.hidden = false;
  await classify(frame);
});

againBtn.addEventListener("click", startCamera);

// Draw a picked photo onto a canvas with its camera orientation (EXIF) applied,
// scaled down so detection stays fast.
async function fileToCanvas(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch (e) {
    bitmap = await new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = reject;
      img.src = url;
    });
  }
  const w = bitmap.width, h = bitmap.height;
  const scale = Math.min(1, 1280 / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.round(w * scale);
  c.height = Math.round(h * scale);
  c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
  return c;
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) return;
  fileInput.value = "";
  stopCamera();
  try {
    const canvas = await fileToCanvas(file);
    showCanvas(canvas);
    startBtn.hidden = false;
    snapBtn.hidden = true;
    againBtn.hidden = true;
    await classify(canvas);
  } catch (err) {
    console.error(err);
    setStatus("Could not open that photo. Try another one.");
  }
});

// Rotate: live view flips 180°; a captured or chosen photo turns 90° each tap and is re-analysed.
rotateBtn.addEventListener("click", async () => {
  if (!video.hidden) {
    liveFlipped = !liveFlipped;
    applyLiveFlip();
  } else if (photoCanvas) {
    showCanvas(rotateCanvas90(photoCanvas));
    await classify(photoCanvas);
  }
});

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}

loadModel();
