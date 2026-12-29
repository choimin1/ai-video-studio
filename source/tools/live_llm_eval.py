"""Optional one-call evaluation: user explicitly chooses whether to incur charges."""
import os,sys,json,getpass
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
from pipeline import llm_summary
r=json.loads((BASE/"results/live/report.json").read_text(encoding="utf-8"))
print("This sends the four synthetic sample transcript cues only, one Responses API call (max 450 output tokens). API fees may apply; no automatic retry.")
if input("Proceed? Type YES: ").strip()!="YES":raise SystemExit("Cancelled. No API call.")
key=getpass.getpass("OpenAI key (hidden): ").strip()
if not key.startswith("sk-"):raise SystemExit("Invalid key format. No API call.")
os.environ["OPENAI_API_KEY"]=key
model=input("Model (Enter = gpt-6.1-terra): ").strip()
if model:os.environ["VIDEO_LLM_MODEL"]=model
try:
 summary=llm_summary(r["cues"])
 out={"status":"completed","scope":"one actual sample summary; schema and cue ID range verified, semantic correctness not measured","summary":summary}
except Exception as e:
 out={"status":"failed","scope":"one attempted request, no retry; charges may still apply","error":type(e).__name__,"message":str(e)[:160].replace(key,"[redacted]")}
finally:
 os.environ.pop("OPENAI_API_KEY",None)
dst=BASE/"results/live-llm-summary.json";dst.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2));print("Saved:",dst)
