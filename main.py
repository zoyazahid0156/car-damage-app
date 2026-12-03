from contextlib import asynccontextmanager
from pathlib import Path
import base64
import hashlib
import hmac
import json
import os
import secrets
import shutil
import threading
import time
import traceback
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import damage_pipeline as pipeline
import price_scraper as ps          # your Selenium / PakWheels code (unchanged)


ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "api_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
ALLOWED_EXTS = IMAGE_EXTS | VIDEO_EXTS

# ---- settings you can change with environment variables (Railway: service > Variables)
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 500))     # biggest single file accepted
APP_USER = os.environ.get("APP_USER", "surveyor")             # login name (only used if APP_PASSWORD is set)
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")             # set this to put the whole site behind a login


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = None
    app.state.model_load_error = None

    try:
        print("Loading car part and damage models...")
        app.state.models = pipeline.load_models()
        print("Both models loaded successfully.")
    except Exception:
        app.state.model_load_error = traceback.format_exc()
        print("MODEL LOADING FAILED:")
        print(app.state.model_load_error)

    ps.cleanup_stale_temp_dirs()
    yield


app = FastAPI(
    title="Car Damage Assessment + Part Prices API",
    version="2.0.0",
    lifespan=lifespan,
)

def _auth_cookie():
    """Value of the login cookie: derived from the password, so it cannot be guessed without it."""
    return hmac.new(APP_PASSWORD.encode(), b"car-damage-login", hashlib.sha256).hexdigest()


@app.middleware("http")
async def require_login(request, call_next):
    """If APP_PASSWORD is set, every page, API call and image needs the login.
    The browser asks for the password ONCE; after that a cookie keeps you signed in (so the price search
    and the analysis never trigger the login box again)."""
    if not APP_PASSWORD:
        return await call_next(request)
    cookie = request.cookies.get("cd_auth", "")
    if cookie and secrets.compare_digest(cookie, _auth_cookie()):
        return await call_next(request)
    header = request.headers.get("authorization", "")
    if header.lower().startswith("basic "):
        try:
            user, _, password = base64.b64decode(header[6:]).decode("utf-8").partition(":")
            if (secrets.compare_digest(user.encode(), APP_USER.encode())
                    and secrets.compare_digest(password.encode(), APP_PASSWORD.encode())):
                response = await call_next(request)
                response.set_cookie("cd_auth", _auth_cookie(), max_age=60 * 60 * 24 * 7, httponly=True,
                                    samesite="lax", secure=request.url.scheme == "https"
                                    or request.headers.get("x-forwarded-proto") == "https")
                return response
        except Exception:
            pass
    if request.url.path in ("/prices", "/inspect") or request.url.path.startswith("/inspect/"):
        # a background request from the page: no login box, just a clear message
        return Response('{"detail":"Your login expired. Reload the page and sign in once."}', status_code=401,
                        media_type="application/json")
    return Response("Login required", status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="Car damage assessment"'})


app.mount(
    "/files",
    StaticFiles(directory=str(RUNS_DIR)),
    name="files",
)


# ----------------------------------------------------------------- part prices (Selenium)
# Damage-model part names -> the words people use when listing that part on PakWheels.
PART_SEARCH = {
    "hood": "bonnet", "bonnet": "bonnet", "trunk_lid": "trunk", "trunk": "trunk",
    "taillight": "tail light", "tail_light": "tail light", "headlight": "headlight",
    "wheel": "alloy rim", "tire": "tyre", "side_mirror": "side mirror",
    "windshield": "windshield", "front_windshield": "windshield", "rear_windshield": "rear windshield",
    "license_plate": "number plate", "front_bumper": "front bumper", "rear_bumper": "rear bumper",
    "front_door": "front door", "rear_door": "rear door",
    "front_fender": "fender", "rear_fender": "fender", "fender": "fender",
}


def search_term_for(part):
    """'front_bumper' -> 'front bumper', 'hood' -> 'bonnet'. Unknown names: underscores become spaces."""
    key = "_".join(part.lower().split()).replace("-", "_")
    return PART_SEARCH.get(key, " ".join(key.split("_")))


@app.get("/prices")
def prices(
    car: str = Query(..., min_length=2, max_length=60, description="e.g. honda civic 2017"),
    part: str = Query(..., min_length=2, max_length=60,
                      description="any part: front bumper, headlight, bonnet ... (damage names like hood also work)"),
):
    """Runs your Selenium scraper for ONE part. It takes roughly 20-60 seconds."""
    car = ps.clean_input(car, "car")
    part = ps.clean_input(search_term_for(part), "part")
    cfg = ps.build_config(car, part)

    if not ps.BROWSER_SLOTS.acquire(timeout=ps.QUEUE_TIMEOUT):
        raise HTTPException(503, "Server is busy, please try again shortly.")
    ps.LAST_NOTE["text"] = ""
    try:
        items = ps.fetch_prices(cfg)
    except ps.TimeoutException as ex:
        print("PakWheels timeout:", getattr(ex, "msg", ex))
        raise HTTPException(504, "PakWheels took too long to respond. " + str(getattr(ex, "msg", "") or "")[:200])
    except ps.WebDriverException as ex:
        print(traceback.format_exc())
        reason = " ".join(str(getattr(ex, "msg", "") or ex).split())[:300]
        raise HTTPException(502, "Browser error while searching PakWheels: " + reason)
    finally:
        ps.BROWSER_SLOTS.release()

    message = None
    if items is None:
        items, message = [], ("No listings found on PakWheels (or the page did not load). "
                              + (ps.LAST_NOTE.get("text") or ""))
    elif not items:
        message = "Listings were found, but none were a complete part."
    return {"car": car, "part": part, "search": cfg["search"], "count": len(items),
            "results": items, "message": message}


@app.get("/health")
def health():
    models = getattr(app.state, "models", None)

    return {
        "status": "ok" if models is not None else "model_load_error",
        "models_loaded": models is not None,
        "model_load_error": getattr(app.state, "model_load_error", None),
        "part_model": str(pipeline.PART_MODEL),
        "part_model_exists": Path(pipeline.PART_MODEL).is_file(),
        "damage_model": str(pipeline.DAMAGE_MODEL),
        "damage_model_exists": Path(pipeline.DAMAGE_MODEL).is_file(),
    }


# ----------------------------------------------------------------- background jobs
# A video can take minutes. The web address of a hosting service (Railway) cuts a request that lasts too long
# ("upstream error"), so /inspect only saves the upload and starts the analysis in the background; the page then
# asks /inspect/<id> every 2 seconds how far it is. Jobs live in memory (they are lost if the server restarts).
JOBS = {}
JOB_SLOTS = threading.Semaphore(int(os.environ.get("MAX_PARALLEL_JOBS", 1)))   # analyses running at the same time


def build_payload(job_id, result, annotated_count):
    job_dir = RUNS_DIR / job_id
    output_dir = job_dir / "assessed_images"
    annotated_images = [
        {"filename": p.name, "url": f"/files/{job_id}/assessed_images/{p.name}"}
        for p in sorted(output_dir.glob("*_assessed.jpg"))
    ]
    urls_by_filename = {i["filename"]: i["url"] for i in annotated_images}
    for item in result.get("per_image", []):                 # add image URLs to the detailed pipeline result
        filename = item.get("annotated_image")
        if filename:
            item["annotated_image_url"] = urls_by_filename.get(filename)
    (job_dir / "assessment.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "inspection_id": job_id,
        "result": result,
        "annotated_images_saved": annotated_count,
        "annotated_images": annotated_images,
        "json_url": f"/files/{job_id}/assessment.json",
        "review_note": "Severity is an estimate. A surveyor should review the damage and any suspected missing parts.",
    }


def run_job(job_id, models, args):
    job = JOBS[job_id]
    with JOB_SLOTS:                                           # others wait here ("waiting")
        job["status"] = "running"

        def progress(done, total):
            job["done"], job["total"] = done, total

        try:
            result, annotated_count = pipeline.assess_path(*args, progress=progress)
            job["payload"] = build_payload(job_id, result, annotated_count)
            job["status"] = "done"
        except (FileNotFoundError, ValueError) as exc:
            job["error"], job["status"] = str(exc), "error"
        except Exception as exc:
            print("ASSESSMENT FAILED:")
            print(traceback.format_exc())
            job["error"], job["status"] = f"Assessment failed: {type(exc).__name__}: {exc}", "error"
        finally:
            shutil.rmtree(RUNS_DIR / job_id / "input", ignore_errors=True)   # the upload is no longer needed


@app.get("/inspect/{inspection_id}")
def inspect_status(inspection_id: str):
    job = JOBS.get(inspection_id)
    if job is None:
        raise HTTPException(404, "Unknown inspection (the server may have restarted). Please upload again.")
    if job["status"] == "done":
        return {"status": "done", **job["payload"]}
    if job["status"] == "error":
        return {"status": "error", "error": job["error"]}
    return {"status": job["status"], "done": job["done"], "total": job["total"]}


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


@app.post("/inspect")
async def inspect(
    files: list[UploadFile] = File(...),
    mode: str = Form("claim"),
    make: str = Form(""),
    model: str = Form(""),
    year: str = Form(""),
    variant: str = Form(""),
    min_frames: int = Form(0),
    show_all_parts: bool = Form(False),
    damage_conf: float = Form(0.15),
    video_fps: float = Form(0),
    save_all_frames: bool = Form(False),
):
    models = getattr(app.state, "models", None)

    if models is None:
        error = getattr(app.state, "model_load_error", None)
        raise HTTPException(
            status_code=503,
            detail="Models failed to load. Check /health. "
                   + (error or "No exception details available."),
        )

    if mode not in {"claim", "batch"}:
        raise HTTPException(
            status_code=400,
            detail="Mode must be claim or batch.",
        )

    if not 0.02 <= damage_conf <= 0.9:
        raise HTTPException(status_code=400, detail="damage_conf must be between 0.02 and 0.9.")

    if not 0 <= video_fps <= 120:
        raise HTTPException(status_code=400, detail="video_fps must be between 0 and 120.")

    if min_frames < 0:
        raise HTTPException(
            status_code=400,
            detail="min_frames cannot be negative.",
        )

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Select at least one image or video.",
        )

    suffixes = [
        Path(f.filename or "").suffix.lower()
        for f in files
    ]

    if any(ext not in ALLOWED_EXTS for ext in suffixes):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Use JPG, PNG, BMP, WEBP, "
                   "MP4, MOV, AVI, MKV, M4V or WEBM.",
        )

    video_files = [
        ext in VIDEO_EXTS for ext in suffixes
    ]

    if any(video_files):
        if len(files) != 1:
            raise HTTPException(
                status_code=400,
                detail="Upload one video OR multiple photos, not both.",
            )

        if mode != "claim":
            raise HTTPException(
                status_code=400,
                detail="Videos must use claim mode.",
            )

    if len(files) > 60:
        raise HTTPException(
            status_code=400,
            detail="Maximum 60 photos per inspection.",
        )

    inspection_id = uuid.uuid4().hex[:12]
    job_dir = RUNS_DIR / inspection_id
    input_dir = job_dir / "input"
    output_dir = job_dir / "assessed_images"

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        saved_files = []

        for index, upload in enumerate(files, start=1):
            suffix = Path(upload.filename or "").suffix.lower()
            destination = input_dir / f"upload_{index:03d}{suffix}"

            try:
                total = 0

                with destination.open("wb") as out:
                    while True:
                        chunk = await upload.read(1024 * 1024)

                        if not chunk:
                            break

                        total += len(chunk)

                        if total > MAX_UPLOAD_MB * 1024 * 1024:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Each uploaded file must be {MAX_UPLOAD_MB} MB or smaller.",
                            )

                        out.write(chunk)

                if total == 0:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Uploaded file {index} is empty.",
                    )

                saved_files.append(destination)

            finally:
                await upload.close()

        # A video is passed as a file. Photos are passed as a folder.
        input_path = (
            saved_files[0]
            if video_files[0]
            else input_dir
        )

        vehicle = {
            "make": make.strip(),
            "model": model.strip(),
            "year": year.strip(),
            "variant": variant.strip(),
        }

        if len(JOBS) > 200:                                   # forget the oldest finished jobs
            for old_id in [k for k, v in JOBS.items() if v["status"] in ("done", "error")][:100]:
                JOBS.pop(old_id, None)
        JOBS[inspection_id] = {"status": "waiting", "done": 0, "total": 0, "error": None, "payload": None,
                               "created": time.time()}
        args = (str(input_path), models, mode, vehicle, min_frames, str(output_dir), show_all_parts,
                damage_conf, video_fps if video_fps > 0 else None, save_all_frames)
        threading.Thread(target=run_job, args=(inspection_id, models, args), daemon=True).start()
        return {"inspection_id": inspection_id, "status": "waiting"}

    except HTTPException:
        raise
    except Exception as exc:
        print(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc


HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Car Damage Assessment</title>
<style>
body{font-family:Arial,sans-serif;max-width:1000px;margin:25px auto;padding:0 16px;color:#18212f}
.panel{border:1px solid #d9dee7;border-radius:12px;padding:16px;margin:14px 0}
.grid,.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
label{display:block;font-weight:bold;margin:12px 0 5px}
input,select,button{font:inherit;box-sizing:border-box;padding:10px;border-radius:7px}
input:not([type=checkbox]),select{width:100%;border:1px solid #b9c2d0}
button{margin-top:16px;background:#1d4ed8;color:white;border:0;cursor:pointer}
button.small{margin:8px 0 0;padding:6px 12px;font-size:14px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #d9dee7;padding:6px;text-align:left}td.n,th.n{text-align:right}
.muted{color:#596579}#status{white-space:pre-wrap;overflow-wrap:anywhere}
.card{border:1px solid #d9dee7;border-radius:9px;padding:12px;overflow-wrap:anywhere}
img{width:100%;height:auto;border-radius:7px;margin-top:8px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;overflow:auto}
</style>
</head>
<body>
<h1>Car Damage Assessment</h1>
<p class="muted">Upload several photos of one car or one video.
View detected damaged parts, severity, counts and annotated images.</p>

<form id="form" class="panel">
<label>Input type</label>
<select id="kind">
<option value="photos">Multiple photos of the same car</option>
<option value="video">One video</option>
<option value="batch">Photos of different cars (batch)</option>
</select>

<div class="grid">
<div><label>Make (optional)</label><input name="make" placeholder="Honda"></div>
<div><label>Model (optional)</label><input name="model" placeholder="Civic"></div>
<div><label>Year (optional)</label><input name="year" placeholder="2017"></div>
<div><label>Variant (optional)</label><input name="variant" placeholder="Oriel"></div>
</div>

<label>Select photos or video</label>
<input id="files" type="file" multiple required
accept="image/jpeg,image/png,image/webp,image/bmp">

<p class="muted" id="hint">Choose multiple photos of one car.</p>

<label>Damage sensitivity (lower finds more damage, more false alarms)</label>
<input name="damage_conf" type="number" step="0.01" min="0.02" max="0.9" value="0.15">

<div id="videoOpts">
<label>Video: frames analysed per second (0 = default 3; 30 = about every frame, slower)</label>
<input name="video_fps" type="number" step="1" min="0" max="120" value="0">
<label><input type="checkbox" name="save_all_frames" value="true" checked>
Save an annotated image for every frame that shows damage</label>
</div>

<label><input type="checkbox" name="show_all_parts" value="true">
Also show detected undamaged parts</label>

<button id="submit" type="submit">Assess damage</button>
</form>

<div id="status" role="status" aria-live="polite"></div>
<div id="results"></div>

<section class="panel" id="pricePanel">
<h2>Part price (PakWheels)</h2>
<p class="muted">Click "Get price" on a damaged part above, or type any part. Searching takes about 20-60 seconds.</p>
<div class="grid">
<div><label for="priceCar">Car</label><input id="priceCar" placeholder="honda civic 2017"></div>
<div><label for="pricePart">Part</label><input id="pricePart" placeholder="front bumper"></div>
</div>
<button id="priceBtn" type="button">Find price</button>
<div id="priceStatus" role="status" aria-live="polite" class="muted"></div>
<div id="priceOut"></div>
</section>

<script>
const kind=document.getElementById('kind');
const files=document.getElementById('files');
const hint=document.getElementById('hint');
const status=document.getElementById('status');
const results=document.getElementById('results');

function updateInput(){
  files.value='';
  files.multiple=kind.value!=='video';
  files.accept=kind.value==='video'
    ?'.mp4,.mov,.avi,.mkv,.m4v,.webm'
    :'image/jpeg,image/png,image/webp,image/bmp';
  hint.textContent=kind.value==='video'
    ?'Choose one video of the car.'
    :kind.value==='batch'
      ?'Each photo is assessed independently.'
      :'Choose multiple angles of the same car.';
}
kind.addEventListener('change',updateInput);
updateInput();

function esc(v){
  return String(v??'').replace(/[&<>"']/g,c=>({
    '&':'&amp;','<':'&lt;','>':'&gt;',
    '"':'&quot;',"'":'&#39;'
  }[c]));
}

function partCard(p){
  return `<div class="card">
    <strong>${esc(p.part)}</strong>
    <p>Severity: ${esc(p.severity||'unknown')}</p>
    <p>Damage type: ${esc(p.damage_type||'unknown')}</p>
    <p>Count: ${esc(p.count??1)}</p>
    <p>Damaged area: ${esc(p.damage_area_pct??0)}%</p>
    ${p.confidence==='possible'
      ?`<p style="color:#b45309"><b>Possible</b> &mdash; damage seen in only ${esc(p.frames_with_damage)} of ${esc(p.frames_seen)} frames. Please check this spot.</p>`
      :(p.frames_seen>1?`<p class="muted">Seen damaged in ${esc(p.frames_with_damage)} of ${esc(p.frames_seen)} frames.</p>`:'')}
    <button type="button" class="small price-btn" data-part="${esc(p.part)}">Get price</button>
  </div>`;
}

document.getElementById('form').addEventListener('submit',async e=>{
  e.preventDefault();

  if(!files.files.length){
    status.textContent='Please select files first.';
    return;
  }

  const selected=[...files.files];
  const isVideo=kind.value==='video';

  if(isVideo && selected.length!==1){
    status.textContent='Choose exactly one video.';
    return;
  }

  if(!isVideo && selected.some(f=>f.type.startsWith('video/'))){
    status.textContent='Choose photos for this input type.';
    return;
  }

  const vf=e.currentTarget.elements;   // read the form BEFORE any await (currentTarget is cleared afterwards)
  const carText=[vf.make.value,vf.model.value,vf.year.value].map(x=>x.trim()).filter(Boolean).join(' ');
  const fd=new FormData();
  fd.append('mode',kind.value==='batch'?'batch':'claim');
  for(const key of ['make','model','year','variant']){
    fd.append(key,e.currentTarget.elements[key].value);
  }
  fd.append('damage_conf',e.currentTarget.elements.damage_conf.value||'0.15');
  fd.append('video_fps',e.currentTarget.elements.video_fps.value||'0');
  fd.append('save_all_frames',e.currentTarget.elements.save_all_frames.checked?'true':'false');
  fd.append('show_all_parts',
    e.currentTarget.elements.show_all_parts.checked?'true':'false');

  selected.forEach(f=>fd.append('files',f));

  status.textContent='Analysing. Video processing may take some time...';
  results.innerHTML='';
  document.getElementById('submit').disabled=true;

  try{
    async function readJson(resp){
      const text=await resp.text();
      try{return JSON.parse(text);}
      catch(_){throw new Error('The server answered with an error: '+text.slice(0,200));}
    }
    const response=await fetch('/inspect',{method:'POST',body:fd});
    const first=await readJson(response);
    if(!response.ok){
      const detail=first.detail;
      throw new Error(typeof detail==='string'?detail:JSON.stringify(detail));
    }

    // the analysis runs in the background: ask for progress every 2 seconds
    let data=null,failures=0;
    while(!data){
      await new Promise(res=>setTimeout(res,2000));
      let sd;
      try{
        const sr=await fetch('/inspect/'+first.inspection_id);
        sd=await readJson(sr);
        if(!sr.ok)throw new Error(typeof sd.detail==='string'?sd.detail:JSON.stringify(sd.detail));
        failures=0;
      }catch(pollErr){
        if(++failures>=5)throw pollErr;        // a short network hiccup is tolerated
        continue;
      }
      if(sd.status==='done'){data=sd;}
      else if(sd.status==='error'){throw new Error(sd.error);}
      else{
        status.textContent=sd.status==='waiting'
          ?'Waiting for the server to start your analysis...'
          :'Analysing frame '+sd.done+(sd.total?' of about '+sd.total:'')+' ... you can keep this page open.';
      }
    }

    const r=data.result;
    let html='';

    if(r.mode==='claim'){
      const parts=r.damaged_parts||[];
      const counts=r.severity_counts||{};

      html+=`<section class="panel"><h2>Summary</h2>
        <p>Damaged part types: ${parts.length}
        (${r.confirmed_parts??parts.length} confirmed, ${r.possible_parts??0} possible)</p>
        ${r.video_frame_sampling?`<p class="muted">Video: ${r.video_frame_sampling.frames_in_video} frames, analysed ${r.frames_analysed} (every ${r.video_frame_sampling.analysed_every_n_frames}th frame; ${r.video_frame_sampling.skipped_too_blurry} skipped as too blurry). Annotated images are saved only for frames that show damage.</p>`:`<p class="muted">Photos analysed: ${r.frames_analysed}</p>`}
        <p>Minor: ${counts.minor||0} |
        Moderate: ${counts.moderate||0} |
        Severe: ${counts.severe||0}</p>
        <div class="cards">${parts.map(partCard).join('')}</div></section>`;

      html+='<section class="panel"><h2>Missing-part check</h2>';
      if(r.suspected_missing_parts?.length){
        html+='<p>These parts were never seen, although the parts next to them were. Please confirm each one on site.</p>';
        r.suspected_missing_parts.forEach(p=>{
          const near=Object.entries(p.seen_next_to_it||{}).map(([k,v])=>nice(k)+' ('+v+')').join(', ');
          const cnt=p.expected_on_car?` &mdash; ${esc(p.missing_count)} missing (found ${esc(p.found)} of ${esc(p.expected_on_car)}${p.where?': '+esc(p.where.join(', ')):''})`:'';
          html+=`<p><b>${esc(nice(p.part))}</b>${cnt} &mdash; ${esc(p.confidence||'possible')}${near?` <span class="muted">(next to it seen: ${esc(near)})</span>`:''}</p>`;
        });
      }else{
        html+='<p>No missing part suspected.</p>';
      }
      html+=`<p class="muted">${esc(r.missing_part_check||'')} The part detector finds only about half of the parts, so this is a hint, not proof.</p></section>`;
    }else{
      html+=`<section class="panel"><h2>Batch summary</h2>
        <p>${r.images_with_damage} of ${r.images_analysed}
        images show detected damage.</p></section>`;

      (r.images||[]).forEach(im=>{
        html+=`<section class="panel"><h3>${esc(im.image)}</h3>
          <p>Detected damaged part types: ${(im.damaged_parts||[]).length}</p>
          <div class="cards">${(im.damaged_parts||[]).map(partCard).join('')}</div>
        </section>`;
      });
    }

    html+='<section class="panel"><h2>Annotated images</h2><div class="cards">';
    if(!data.annotated_images.length){
      html+='<p>No annotated images were saved.</p>';
    }

    data.annotated_images.forEach(im=>{
      html+=`<div class="card"><strong>${esc(im.filename)}</strong>
        <a href="${esc(im.url)}" target="_blank" rel="noopener">
        <img loading="lazy" src="${esc(im.url)}" alt="Annotated damage"></a>
        <p><a href="${esc(im.url)}" target="_blank" rel="noopener">Open image</a></p>
      </div>`;
    });

    html+='</div><p><a href="'+esc(data.json_url)+
      '" target="_blank" rel="noopener">Open full JSON report</a></p></section>';

    html+='<section class="panel"><p class="muted">'+
      esc(data.review_note)+'</p></section>';

    results.innerHTML=html;
    if(carText) document.getElementById('priceCar').value=carText;
    status.textContent='Analysis complete. Inspection ID: '+data.inspection_id;

  }catch(err){
    status.textContent='Error: '+err.message+
      '\nCheck /health and the VS Code terminal.';
  }finally{
    document.getElementById('submit').disabled=false;
  }
});

const priceStatus=document.getElementById('priceStatus');
const priceOut=document.getElementById('priceOut');
const priceBtn=document.getElementById('priceBtn');
const nice=s=>String(s||'').replace(/_/g,' ');
const pkr=n=>'PKR '+Number(n).toLocaleString('en-US');

async function findPrice(){
  const car=document.getElementById('priceCar').value.trim();
  const part=document.getElementById('pricePart').value.trim();
  if(car.length<2||part.length<2){priceStatus.textContent='Enter the car and the part.';return;}
  priceBtn.disabled=true;priceOut.innerHTML='';
  priceStatus.textContent='Searching PakWheels for "'+part+'" ... this takes 20-60 seconds.';
  try{
    const r=await fetch('/prices?car='+encodeURIComponent(car)+'&part='+encodeURIComponent(part));
    const d=await r.json();
    if(!r.ok){const x=d.detail;throw new Error(typeof x==='string'?x:JSON.stringify(x));}
    priceStatus.textContent='';
    if(!d.results.length){priceOut.innerHTML='<p>'+esc(d.message||'No prices found.')+'</p>';return;}
    const v=d.results.map(x=>x.price_pkr).sort((a,b)=>a-b);
    const med=v.length%2?v[(v.length-1)/2]:Math.round((v[v.length/2-1]+v[v.length/2])/2);
    priceOut.innerHTML='<p><b>'+d.count+'</b> listing(s) for <b>'+esc(d.search)+'</b> &mdash; lowest '+pkr(v[0])+
      ', typical '+pkr(med)+', highest '+pkr(v[v.length-1])+'</p><table><tr><th>Listing</th><th class="n">Price</th></tr>'+
      d.results.map(x=>'<tr><td>'+esc(x.name)+'</td><td class="n">'+pkr(x.price_pkr)+'</td></tr>').join('')+'</table>';
  }catch(err){
    priceStatus.textContent='Error: '+err.message;
  }finally{priceBtn.disabled=false;}
}
priceBtn.addEventListener('click',findPrice);
results.addEventListener('click',ev=>{
  const b=ev.target.closest('.price-btn');
  if(!b)return;
  document.getElementById('pricePart').value=nice(b.dataset.part);
  document.getElementById('pricePanel').scrollIntoView({behavior:'smooth'});
  findPrice();
});
</script>
</body>
</html>
"""