"""Local web front page for the SR project. Put next to upscale.py and run: python app.py"""
import base64, io, json, os, subprocess, sys, tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "sr_experiments"
PORT = 8000
SCALE = 4
MAX_LR_SIDE = 640  # larger inputs are very slow without a GPU
# run folder -> (label, checkpoint file)
RUNS = {
    "edsr_baseline_x4": ("EDSR (most faithful)", "best.pth"),
    "edsr_real_x4": ("EDSR-real (for blurry or JPEG images)", "best.pth"),
    "edsr_gan_v2_x4": ("EDSR-GAN-v2 (balanced)", "latest.pth"),
    "edsr_percep_x4": ("EDSR-percep (sharpest texture)", "latest.pth"),
    "edsr_gan_x4": ("EDSR-GAN v1 (sharp, speckled)", "latest.pth"),
    "srcnn_x4": ("SRCNN (baseline)", "best.pth"),
}


# Optional pretrained restorers (separate Python environment, see restore_worker.py)
RESTORE_PY = Path(os.environ.get("SR_RESTORE_PYTHON", ROOT / ".venv_restore" / "bin" / "python"))
RESTORE_WORKER = ROOT / "restore_worker.py"
RESTORE = {
    "restore_face": ("Restore faces (pretrained GFPGAN)", "face"),
    "restore_general": ("Restore blur and damage (pretrained Real-ESRGAN)", "general"),
}
MAX_RESTORE_SIDE = 512  # CPU restoration is slow


def restore_ready():
    return RESTORE_PY.is_file() and RESTORE_WORKER.is_file()


def models():
    found = {run: label for run, (label, f) in RUNS.items()
             if (EXPERIMENTS / run / "checkpoints" / f).is_file()}
    if restore_ready():
        found.update({k: v[0] for k, v in RESTORE.items()})
    return found


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run_model(req):
    run = req["model"]
    if run not in models():
        raise ValueError("That model's checkpoint was not found.")
    img = Image.open(io.BytesIO(base64.b64decode(req["image"].split(",", 1)[1])))
    img = ImageOps.exif_transpose(img).convert("RGB")
    original = None
    if req["mode"] == "test":
        img.thumbnail((MAX_LR_SIDE * SCALE,) * 2, Image.BICUBIC)
        w, h = (s - s % SCALE for s in img.size)
        if min(w, h) < 64:
            raise ValueError("Image is too small for the test. Use at least 64 x 64 pixels.")
        original = img.crop((0, 0, w, h))
        low = original.resize((w // SCALE, h // SCALE), Image.BICUBIC)
    else:
        limit = MAX_RESTORE_SIDE if run in RESTORE else MAX_LR_SIDE
        if max(img.size) > limit:
            raise ValueError(f"For direct mode use an image up to {limit} px on its longest side, or choose Test mode.")
        low = img
    if run in RESTORE:
        out = run_restore(low, RESTORE[run][1])
        return finish(low, out, original)
    with tempfile.TemporaryDirectory() as tmp:
        src, out_dir = Path(tmp) / "in.png", Path(tmp) / "out"
        dst = out_dir / "in_x4.png"  # upscale.py treats --output as a folder
        low.save(src)
        ckpt = EXPERIMENTS / run / "checkpoints" / RUNS[run][1]
        cmd = [sys.executable, str(ROOT / "upscale.py"), "--ckpt", str(ckpt),
               "--input", str(src), "--output", str(out_dir), "--tile", "128", "--fp32"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
        if p.returncode != 0 or not dst.is_file():
            print(p.stdout, p.stderr)
            raise RuntimeError("upscale.py failed:\n" + (p.stderr or p.stdout)[-1500:])
        out = Image.open(dst).convert("RGB")
    return finish(low, out, original)


def finish(low, out, original):
    result = {"output": data_url(out), "bicubic": data_url(low.resize(out.size, Image.BICUBIC)),
              "input_size": low.size, "output_size": out.size}
    if original:
        result["original"] = data_url(original)
    return result


def run_restore(low, mode):
    """Run the pretrained worker in its own environment."""
    if max(low.size) > MAX_RESTORE_SIDE:
        low = low.copy()
        low.thumbnail((MAX_RESTORE_SIDE,) * 2, Image.BICUBIC)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.png", Path(tmp) / "out.png"
        low.save(src)
        cmd = [str(RESTORE_PY), str(RESTORE_WORKER), "--input", str(src), "--output", str(dst), "--mode", mode]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
        if p.returncode != 0 or not dst.is_file():
            print(p.stdout, p.stderr)
            raise RuntimeError("Restore worker failed:\n" + (p.stderr or p.stdout)[-1500:])
        return Image.open(dst).convert("RGB")


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Super-Resolution Lab</title>
<style>
body{margin:0;font:16px/1.5 system-ui,sans-serif;background:#10141a;color:#e8edf2}
main{max-width:960px;margin:auto;padding:32px 16px}
h1{font-size:2rem;margin:0}p{color:#9aa8b8}
.bar{display:flex;flex-wrap:wrap;gap:12px;padding:16px;background:#19202a;border-radius:10px}
select,input,button{font:inherit;color:inherit;background:#222b37;border:1px solid #344152;border-radius:6px;padding:8px}
button{background:#4fd1c5;color:#08201d;font-weight:600;cursor:pointer}button:disabled{opacity:.5}
#status{white-space:pre-wrap}#view{position:relative;margin-top:16px;overflow:hidden;border-radius:10px}
#view img{display:block;width:100%}#before{position:absolute;inset:0;height:100%}
#line{position:absolute;top:0;bottom:0;width:2px;background:#4fd1c5}
.tag{position:absolute;top:8px;background:#000a;padding:2px 8px;border-radius:4px}
#slider{width:100%;padding:0}[hidden]{display:none!important}
#orig{max-width:100%}a{color:#4fd1c5}
table{border-collapse:collapse;width:100%}td,th{padding:6px;border-bottom:1px solid #344152;text-align:left}
</style></head><body><main>
<h1>Super-Resolution Lab</h1>
<p>×4 image super-resolution with SRCNN and EDSR models trained from scratch on DIV2K. Models marked "pretrained" are third-party restorers that can invent detail, so use them for comparison only.</p>
<div class="bar">
<input type="file" id="file" accept="image/*">
<select id="model"></select>
<select id="mode"><option value="test">Test mode: shrink 4×, then restore</option>
<option value="direct">Direct: upscale my small image</option></select>
<button id="go">Upscale</button></div>
<p id="status"></p>
<section id="result" hidden>
<div id="view"><img id="after" alt="Model output"><img id="before" alt="Bicubic upscaling"><div id="line"></div>
<span class="tag" style="left:8px">Bicubic</span><span class="tag" style="right:8px">Model</span></div>
<input type="range" id="slider" min="0" max="100" value="50" aria-label="Compare">
<p><a id="save" download="upscaled_x4.png">Download model output</a></p>
<div id="origbox"><h2>Original (ground truth)</h2><img id="orig" alt="Original"></div>
</section>
<h2>Results on 20 DIV2K validation images</h2>
<table><tr><th>Method</th><th>PSNR</th><th>SSIM</th><th>LPIPS (lower is better)</th></tr>
<tr><td>Bicubic</td><td>28.95</td><td>0.797</td><td>0.380</td></tr>
<tr><td>SRCNN</td><td>29.62</td><td>0.818</td><td>0.342</td></tr>
<tr><td>EDSR</td><td>30.38</td><td>0.835</td><td>0.299</td></tr>
<tr><td>EDSR-GAN-v2</td><td>30.06</td><td>0.826</td><td>0.220</td></tr>
<tr><td>EDSR-percep</td><td>29.44</td><td>0.810</td><td>0.195</td></tr>
<tr><td>EDSR-GAN v1</td><td>28.45</td><td>0.779</td><td>0.188</td></tr></table>
<p>Models were trained on clean bicubic downscaling. Blur, noise and JPEG damage may be amplified.</p>
</main><script>
const $=id=>document.getElementById(id);
function split(){const v=$('slider').value;$('before').style.clipPath=`inset(0 ${100-v}% 0 0)`;$('line').style.left=v+'%'}
$('slider').oninput=split;
fetch('/models').then(r=>r.json()).then(m=>{
 for(const [k,v] of Object.entries(m))$('model').add(new Option(v,k));
 if(!Object.keys(m).length){$('go').disabled=true;$('status').textContent='No checkpoints found. Put the sr_experiments folder next to app.py and reload.'}});
$('go').onclick=()=>{
 const f=$('file').files[0];if(!f){$('status').textContent='Choose an image first.';return}
 $('go').disabled=true;$('result').hidden=true;
 const reader=new FileReader();
 reader.onload=async()=>{
  $('status').textContent='Upscaling... on a CPU this can take a few minutes.';
  try{
   const r=await fetch('/upscale',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({image:reader.result,model:$('model').value,mode:$('mode').value})});
   const d=await r.json();if(d.error)throw new Error(d.error);
   $('after').src=d.output;$('before').src=d.bicubic;$('save').href=d.output;
   $('origbox').hidden=!d.original;if(d.original)$('orig').src=d.original;
   $('status').textContent=`Input ${d.input_size.join(' × ')} → output ${d.output_size.join(' × ')}`;
   $('result').hidden=false;split();
  }catch(e){$('status').textContent=e.message}
  $('go').disabled=false};
 reader.readAsDataURL(f)};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, PAGE, "text/html")
        elif self.path == "/models":
            self.reply(200, json.dumps(models()))
        else:
            self.reply(404, "{}")

    def do_POST(self):
        if self.path != "/upscale" or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, "{}")
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply(200, json.dumps(run_model(req)))
        except Exception as e:
            self.reply(400, json.dumps({"error": str(e)}))


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
