import os, pickle
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)
with open(os.path.join(os.path.dirname(__file__), "LR.pkl"), "rb") as f:
    model = pickle.load(f)

# CHECK THESE: they must match the encoding used in your training notebook.
# (Assumed: sklearn LabelEncoder, i.e. alphabetical order.)
CHOICES = {
    "education_level": {"Graduate": 0, "High school": 1, "No formal": 2, "Postgraduate": 3},
    "employment_status": {"Employed": 0, "Retired": 1, "Student": 2, "Unemployed": 3},
    "smoking_status ": {"Current": 0, "Former": 1, "Never": 2},  # trailing space is in the model
    "family_history_diabetes": {"No": 0, "Yes": 1},
    "diagnosed_diabetes": {"No": 0, "Yes": 1},
}
# name: (label, min, max, default)
NUMBERS = {
    "age": ("Age (years)", 1, 110, 45),
    "physical_activity_minutes_per_week": ("Activity (min/week)", 0, 2000, 120),
    "bmi": ("BMI", 10, 70, 26),
    "waist_to_hip_ratio": ("Waist-to-hip ratio", 0.5, 1.5, 0.86),
    "systolic_bp": ("Systolic BP", 70, 250, 120),
    "diastolic_bp": ("Diastolic BP", 40, 150, 78),
    "cholesterol_total": ("Total cholesterol", 80, 400, 185),
    "hdl_cholesterol": ("HDL", 15, 120, 52),
    "ldl_cholesterol": ("LDL", 30, 300, 105),
    "triglycerides": ("Triglycerides", 30, 800, 125),
    "glucose_fasting": ("Fasting glucose", 50, 350, 98),
    "glucose_postprandial": ("After-meal glucose", 60, 500, 140),
    "insulin_level": ("Insulin level", 1, 100, 9),
    "hba1c": ("HbA1c (%)", 3, 18, 5.6),
    "diabetes_risk_score": ("Risk score", 0, 100, 30),
}
SECTIONS = {
    "Your profile": ["age", "education_level", "employment_status", "smoking_status ",
                     "family_history_diabetes", "diagnosed_diabetes", "physical_activity_minutes_per_week"],
    "Body and heart": ["bmi", "waist_to_hip_ratio", "systolic_bp", "diastolic_bp",
                       "cholesterol_total", "hdl_cholesterol", "ldl_cholesterol", "triglycerides"],
    "Blood sugar": ["glucose_fasting", "glucose_postprandial", "insulin_level", "hba1c", "diabetes_risk_score"],
}

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sugar City: diabetes stage check</title>
<link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@700;900&family=Barlow:wght@400;600&display=swap" rel="stylesheet">
<style>{% raw %}
:root{--ink:#070b14;--gold:#d8b26a;--ivory:#f3ead8;--emerald:#3fbf9b;--wine:#8e2446}
*{box-sizing:border-box;margin:0}html{scroll-behavior:smooth}
body{background:var(--ink);color:var(--ivory);font:16px Barlow,sans-serif}
#city{position:fixed;inset:0;width:100%;height:100%;z-index:-1}
#glow{position:fixed;width:520px;height:520px;margin:-260px;left:0;top:0;pointer-events:none;background:radial-gradient(#d8b26a22,#0000 65%)}
h1,legend,.btn{font-family:Cinzel,serif}
#hero{height:125vh;padding:22vh 20px 0;text-align:center}
h1{font-size:clamp(3.4rem,11vw,9rem);font-weight:900;background:linear-gradient(100deg,#8a6a30 20%,#fff3cf 40%,var(--gold) 55%,#8a6a30 80%) 0/250% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:foil 5s linear infinite}
h1 span{display:inline-block}
@keyframes foil{to{background-position:-250% 0}}
#hero p{max-width:440px;margin:18px auto 30px;font-size:1.15rem;text-shadow:0 2px 8px #000}
.btn{display:inline-block;background:var(--ink);color:var(--gold);border:1px solid var(--gold);outline:1px solid var(--gold);outline-offset:4px;padding:15px 36px;font-size:1.1rem;text-decoration:none;cursor:pointer;transition:background .3s,color .3s,transform .15s}
.btn:hover{background:var(--gold);color:var(--ink)}
.btn:focus-visible,input:focus,select:focus{outline:3px solid var(--emerald)}
main{max-width:1100px;margin:auto;padding:40px 20px;display:grid;grid-template-columns:1fr 280px;gap:28px;align-items:start}
aside{grid-column:2;grid-row:1;position:sticky;top:20px}#radar{width:100%}
form{grid-column:1;grid-row:1;perspective:1200px;min-width:0}
fieldset{position:relative;margin-bottom:34px;padding:22px;border:1px solid #d8b26a55;background:linear-gradient(140deg,#101a2eee,#0a101ee6);transform:rotateX(var(--x,0)) rotateY(var(--y,0));transition:transform .2s}
fieldset::after{content:"";position:absolute;inset:0;pointer-events:none;background:radial-gradient(300px at var(--mx,-400px) var(--my,-400px),#f3ead81c,#0000)}
legend{font-size:1.5rem;color:var(--gold);padding:0 12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:18px}
label span{display:block;margin-bottom:4px;color:#cdbf9f}
input,select{width:100%;padding:10px 4px;background:#0c1424;color:var(--ivory);border:0;border-bottom:1px solid #d8b26a77;font:inherit}
#out,.note{grid-column:1/-1}#word{width:100%;height:220px;display:none}
.bar{display:grid;grid-template-columns:130px 1fr 60px;gap:12px;align-items:center;margin:10px 0}
.bar i{height:8px;background:linear-gradient(90deg,var(--wine),var(--gold));transform-origin:left;transform:scaleX(0);transition:transform 1.4s cubic-bezier(.2,.9,.2,1)}
.note{opacity:.7}
#shutter{position:fixed;inset:0;z-index:9;display:flex;pointer-events:none}
#shutter i{flex:1;background:var(--ink);border-right:1px solid var(--gold);animation:open 1s .3s cubic-bezier(.8,0,.2,1) forwards}
#shutter i:nth-child(even){--to:101%}#shutter i:nth-child(2),#shutter i:nth-child(4){animation-delay:.45s}
@keyframes open{to{transform:translateY(var(--to,-101%))}}
@media(max-width:800px){main{grid-template-columns:1fr}aside{display:none}form{grid-column:1}}
@media(prefers-reduced-motion:reduce){#shutter,#glow{display:none}h1{animation:none}}
#radar{background:#070b14e6;border:1px solid #d8b26a55;border-radius:50%}
{% endraw %}</style></head><body>
<div id="shutter"><i></i><i></i><i></i><i></i><i></i></div><canvas id="city"></canvas><div id="glow"></div>
<header id="hero"><h1 aria-label="Sugar City">Sugar City</h1>
<p>Scroll to fly through the night. Then enter your numbers and reveal your predicted stage.</p>
<a class="btn" href="#check">Enter the city</a></header>
<main id="check"><aside><canvas id="radar" width="520" height="520" aria-label="Live chart of your vitals"></canvas></aside><form id="f">
{% for title, fields in sections.items() %}
 <fieldset><legend>{{ title }}</legend><div class="grid">
 {% for n in fields %}<label>
  {% if n in choices %}<span>{{ n.strip().replace('_',' ').capitalize() }}</span>
   <select name="{{ n }}">{% for text, v in choices[n].items() %}<option value="{{ v }}">{{ text }}</option>{% endfor %}</select>
  {% else %}{% set m = numbers[n] %}<span>{{ m[0] }}</span>
   <input type="number" step="any" required name="{{ n }}" min="{{ m[1] }}" max="{{ m[2] }}" value="{{ m[3] }}">{% endif %}
 </label>{% endfor %}
 </div></fieldset>
{% endfor %}
 <button class="btn">Predict my stage</button>
</form>
<section id="out" aria-live="polite"><canvas id="word"></canvas><div id="bars"></div></section>
<p class="note">This is a student-style machine learning demo, not a medical diagnosis. Please confirm any concern with a doctor and lab tests.</p>
</main><script>{% raw %}
const $ = s => document.querySelector(s), calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const city = $("#city"), g = city.getContext("2d"), form = $("#f");
let W, H, mx = 0, my = 0, cam = 0, speed = 0;
function size() { W = city.width = innerWidth; H = city.height = innerHeight; }
size(); addEventListener("resize", size);

// 3D city: every tower is projected by hand, no libraries
const DEPTH = 3200;
const towers = Array.from({ length: 90 }, (_, i) => ({
  x: (i % 2 ? 1 : -1) * (230 + Math.random() * 800), z: Math.random() * DEPTH,
  w: 90 + Math.random() * 120, h: 150 + Math.random() * 600, seed: i }));
const P = (x, y, z) => { const f = 500 / z; return [W / 2 + (x - mx * 140) * f, H * .55 + (y - my * 60) * f]; };
function quad(pts, fill) { g.beginPath(); pts.forEach(p => g.lineTo(...p)); g.closePath(); g.fillStyle = fill; g.fill(); }
function draw(t) {
  const sky = g.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, "#050914"); sky.addColorStop(.52, "#4a1832"); sky.addColorStop(.56, "#d8955a"); sky.addColorStop(.57, "#070b14");
  g.fillStyle = sky; g.fillRect(0, 0, W, H);
  const target = scrollY * 1.6 + (calm ? 0 : t * .09);
  speed = target - cam; cam += speed * .08;
  for (let k = -1; k <= 1; k += 2) for (let i = 0; i < 26; i++) { // road light trails
    const z = 60 + (((i * 130 - cam * (k > 0 ? 2.5 : 1.5)) % DEPTH) + DEPTH) % DEPTH;
    g.strokeStyle = k > 0 ? "#f3ead8" : "#c22f55"; g.lineWidth = Math.min(5, 600 / z);
    g.beginPath(); g.moveTo(...P(k * 90, 130, z)); g.lineTo(...P(k * 90, 130, z + 30 + Math.min(Math.abs(speed), 200))); g.stroke();
  }
  towers.map(b => ({ b, z: 80 + (((b.z - cam) % DEPTH) + DEPTH) % DEPTH })).sort((a, c) => c.z - a.z).forEach(({ b, z }) => {
    const l = b.x - b.w / 2, r = b.x + b.w / 2, top = 140 - b.h, side = b.x < 0 ? r : l, far = z + 120;
    g.globalAlpha = Math.min(1, (DEPTH - z) / 900);
    quad([P(side, 140, z), P(side, top, z), P(side, top, far), P(side, 140, far)], "#16233d");
    quad([P(l, 140, z), P(l, top, z), P(r, top, z), P(r, 140, z)], "#0b1224");
    const a = P(l, top, z), s = 500 / z;
    g.fillStyle = b.seed % 5 ? "#d8b26a" : "#3fbf9b";
    if (z < 1900) for (let y = 20; y < b.h - 20; y += 34) for (let x = 12; x < b.w - 16; x += 26)
      if ((x * 7 + y * 13 + b.seed * 31) % 11 < 4) g.fillRect(a[0] + x * s, a[1] + y * s, 9 * s, 14 * s);
    g.strokeStyle = "#d8b26a66"; g.lineWidth = 1; g.beginPath(); g.moveTo(...a); g.lineTo(...P(r, top, z)); g.stroke();
    g.globalAlpha = 1;
  });
  drawWord();
  requestAnimationFrame(draw);
}

// Title letters drop in one by one
const h1 = $("h1");
h1.innerHTML = [...h1.textContent].map(c => c === " " ? " " : `<span>${c}</span>`).join("");
h1.style.animation = "none"; h1.style.color = "var(--gold)";
if (!calm) h1.querySelectorAll("span").forEach((s, i) => s.animate(
  [{ opacity: 0, transform: "perspective(600px) translateZ(400px) rotateX(-90deg)" }, { opacity: 1, transform: "none" }],
  { duration: 900, delay: 900 + i * 90, fill: "backwards", easing: "cubic-bezier(.2,1.4,.3,1)" }));

// Cursor light, tilting panels, magnetic buttons
addEventListener("pointermove", e => {
  mx = e.clientX / W - .5; my = e.clientY / H - .5;
  $("#glow").style.transform = `translate(${e.clientX}px,${e.clientY}px)`;
  if (calm) return;
  document.querySelectorAll("fieldset,.btn").forEach(el => {
    const r = el.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const inside = x > 0 && y > 0 && x < r.width && y < r.height;
    if (el.matches(".btn")) el.style.transform = inside ? `translate(${(x - r.width / 2) * .15}px,${(y - r.height / 2) * .3}px)` : "";
    else { el.style.setProperty("--mx", x + "px"); el.style.setProperty("--my", y + "px");
      el.style.setProperty("--x", inside ? (.5 - y / r.height) * 2 + "deg" : "0deg");
      el.style.setProperty("--y", inside ? (x / r.width - .5) * 3 + "deg" : "0deg"); }
  });
});

// Live radar of your vitals
const AXES = [["bmi", "BMI"], ["systolic_bp", "BP"], ["cholesterol_total", "Chol"], ["glucose_fasting", "Fasting"], ["hba1c", "HbA1c"], ["triglycerides", "Trig"]];
function radar() {
  const c = $("#radar").getContext("2d"), at = (i, r) => [260 + Math.cos(i * Math.PI / 3 - Math.PI / 2) * r, 260 + Math.sin(i * Math.PI / 3 - Math.PI / 2) * r];
  const shape = (rad, stroke, fill) => { c.beginPath(); AXES.forEach((_, i) => c.lineTo(...at(i, rad(i)))); c.closePath(); c.strokeStyle = stroke; c.stroke(); if (fill) { c.fillStyle = fill; c.fill(); } };
  c.clearRect(0, 0, 520, 520); c.lineWidth = 2; c.font = "24px Barlow"; c.textAlign = "center";
  [50, 100, 150, 190].forEach(r => shape(() => r, "#d8b26a44"));
  shape(i => { const el = form.elements[AXES[i][0]]; return 190 * Math.max(.03, Math.min(1, (el.value - el.min) / (el.max - el.min))); }, "#3fbf9b", "#3fbf9b55");
  c.fillStyle = "#f3ead8"; AXES.forEach((a, i) => c.fillText(a[1], ...at(i, 225)));
}
form.addEventListener("input", radar); radar();

// Result name assembles from thousands of gold particles
const word = $("#word"), w = word.getContext("2d");
let dots = [];
function buildWord(text) {
  word.style.display = "block"; word.width = word.clientWidth; word.height = 220;
  const fs = Math.min(110, word.width / text.length * 1.4);
  w.font = `900 ${fs}px Cinzel`; w.textAlign = "center"; w.textBaseline = "middle"; w.fillText(text, word.width / 2, 110);
  const px = w.getImageData(0, 0, word.width, 220).data; dots = [];
  for (let y = 0; y < 220; y += 3) for (let x = 0; x < word.width; x += 3)
    if (px[(y * word.width + x) * 4 + 3] > 128) dots.push({ tx: x, ty: y, x: calm ? x : Math.random() * word.width, y: calm ? y : Math.random() * 220, k: .03 + Math.random() * .05 });
}
function drawWord() {
  if (!dots.length) return;
  w.clearRect(0, 0, word.width, 220); w.fillStyle = "#e9c87f";
  for (const d of dots) { d.x += (d.tx - d.x) * d.k; d.y += (d.ty - d.y) * d.k; w.fillRect(d.x, d.y, 2.4, 2.4); }
}

form.addEventListener("submit", async e => {
  e.preventDefault();
  const btn = form.querySelector("button"), bars = $("#bars");
  btn.disabled = true; btn.textContent = "Reading your numbers";
  try {
    const res = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.fromEntries(new FormData(form))) });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error);
    buildWord(d.result);
    bars.innerHTML = d.probs.map(([c, p]) => `<div class="bar"><span>${c}</span><i data-p="${p / 100}"></i><b>${p}%</b></div>`).join("");
    setTimeout(() => bars.querySelectorAll("i").forEach(i => i.style.transform = `scaleX(${i.dataset.p})`), 80);
  } catch (err) { dots = []; word.style.display = "none"; bars.textContent = "Prediction failed. " + err.message; }
  btn.disabled = false; btn.textContent = "Predict my stage";
  $("#out").scrollIntoView({ block: "center" });
});
requestAnimationFrame(draw);
{% endraw %}</script></body></html>
"""

@app.get("/")
def home():
    return render_template_string(PAGE, sections=SECTIONS, choices=CHOICES, numbers=NUMBERS)

@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    row = {}
    try:
        for name in model.feature_names_in_:
            value = float(data[name])
            if name in NUMBERS:
                label, lo, hi, _ = NUMBERS[name]
                if not lo <= value <= hi:
                    return jsonify(error=f"{label} must be between {lo} and {hi}."), 400
            elif value not in CHOICES[name].values():
                return jsonify(error=f"Pick a valid option for {name.strip()}."), 400
            row[name] = value
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Fill in every field with a number."), 400
    probs = model.predict_proba(pd.DataFrame([row]))[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda p: -p[1])
    return jsonify(result=str(ranked[0][0]), probs=[[str(c), round(float(p) * 100, 1)] for c, p in ranked])

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))