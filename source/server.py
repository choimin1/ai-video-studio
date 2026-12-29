from pathlib import Path
import os, re, json, uuid, time, threading, shutil, importlib.util
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pipeline import analyze, MAX_BYTES

BASE=Path(__file__).resolve().parent
JOBS=Path(os.getenv("VIDEO_JOBS_DIR",str(BASE/"jobs"))).resolve();JOBS.mkdir(parents=True,exist_ok=True)
app=FastAPI(title="AI Video Studio",docs_url=None,redoc_url=None)
pool=ThreadPoolExecutor(max_workers=1)
jobs={};lock=threading.Lock()
ALLOWED={"preview.mp4","captioned.mp4","captions.srt","captions.vtt","report.json"}
VALID=re.compile(r"^[a-f0-9]{32}$")
@app.middleware("http")
async def local_guard(request:Request,call_next):
    # Keep state-changing requests same-origin; prevent ordinary DNS rebinding hostnames.
    host=request.headers.get("host","").split(":")[0]
    if host not in ("127.0.0.1","localhost","testserver"):
        return JSONResponse({"detail":"local host only"},403)
    if request.method=="POST" and request.headers.get("origin") not in (None,"http://"+request.headers["host"]):
        return JSONResponse({"detail":"cross-origin request blocked"},403)
    return await call_next(request)

@app.get("/api/health")
def health():
    return {"ready":bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),"whisper_package":importlib.util.find_spec("faster_whisper") is not None,"opencv":importlib.util.find_spec("cv2") is not None,"llm_enabled":bool(os.environ.get("OPENAI_API_KEY")),"max_mb":200,"max_seconds":300}

def put(jid,**update):
    with lock:
        jobs.setdefault(jid,{}).update(update)
        dest=JOBS/jid/"status.json"
        tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(jobs[jid],ensure_ascii=False),encoding="utf-8");tmp.replace(dest)
def task(jid,src,mode,reference,expected,external):
    try:
        put(jid,status="running",stage="probe")
        analyze(src,JOBS/jid,mode,reference,expected,external,lambda stage:put(jid,stage=stage))
        put(jid,status="done",stage="done")
    except Exception as e:
        put(jid,status="failed",stage="failed",error=str(e)[:700])

def new_job():
    with lock:
        if sum(x.get("status") in ("queued","running") for x in jobs.values())>=3: raise HTTPException(429,"대기 작업이 많습니다. 완료 후 시도하세요.")
        jid=uuid.uuid4().hex;(JOBS/jid).mkdir()
        jobs[jid]={"id":jid,"status":"queued","stage":"upload"}
    return jid

@app.post("/api/sample")
def sample(mode:str=Form("provided"),external:bool=Form(False)):
    if mode not in ("provided","whisper","none"): raise HTTPException(400,"지원하지 않는 모드")
    if external and not os.environ.get("OPENAI_API_KEY"): raise HTTPException(400,"API 키 미설정")
    jid=new_job();put(jid,status="queued",stage="queued",name="City of Tomorrow · synthetic sample")
    pool.submit(task,jid,BASE/"sample/demo.mp4",mode,(BASE/"sample/reference.srt").read_text(encoding="utf-8"),[4,8,12],external)
    return {"id":jid}

@app.post("/api/jobs")
async def upload(video:UploadFile=File(...),transcript:UploadFile|None=File(None),mode:str=Form("whisper"),external:bool=Form(False)):
    if mode not in ("provided","whisper","none"): raise HTTPException(400,"지원하지 않는 모드")
    if mode=="provided" and transcript is None: raise HTTPException(400,"참조 SRT 파일이 필요합니다.")
    if external and not os.environ.get("OPENAI_API_KEY"): raise HTTPException(400,"API 키 미설정")
    suffix=Path(video.filename or "").suffix.lower()
    if suffix not in (".mp4",".mov",".webm",".mkv"): raise HTTPException(400,"MP4, MOV, WEBM, MKV 지원")
    jid=new_job();src=JOBS/jid/("input"+suffix)
    try:
        total=0
        with src.open("wb") as f:
            while chunk:=await video.read(1024*1024):
                total+=len(chunk)
                if total>MAX_BYTES: raise HTTPException(413,"최대 200MB")
                f.write(chunk)
        if not total: raise HTTPException(400,"빈 파일")
        reference=None
        if transcript:
            raw=await transcript.read(1024*1024+1)
            if len(raw)>1024*1024: raise HTTPException(413,"SRT 최대 1MB")
            reference=raw.decode("utf-8-sig")
        put(jid,status="queued",stage="queued",name=Path(video.filename or "video").name[:100])
        pool.submit(task,jid,src,mode,reference,None,external)
        return {"id":jid}
    except Exception:
        with lock: jobs.pop(jid,None)
        shutil.rmtree(JOBS/jid,ignore_errors=True);raise
    finally:
        await video.close()
        if transcript: await transcript.close()

@app.get("/api/jobs/{jid}")
def status(jid:str):
    if not VALID.fullmatch(jid): raise HTTPException(404)
    p=JOBS/jid/"status.json"
    if not p.is_file(): raise HTTPException(404)
    state=json.loads(p.read_text(encoding="utf-8"))
    if jid not in jobs and state.get("status") in ("running","queued"): state.update(status="failed",error="이전 실행이 중단되었습니다. 다시 분석하세요.")
    return state

@app.get("/api/jobs/{jid}/files/{name}")
def artifact(jid:str,name:str):
    if not VALID.fullmatch(jid) or not (name in ALLOWED or re.fullmatch(r"scene-\d{3}\.jpg",name)): raise HTTPException(404)
    p=JOBS/jid/name
    if not p.is_file(): raise HTTPException(404)
    return FileResponse(p)

app.mount("/",StaticFiles(directory=BASE/"web",html=True),name="web")
