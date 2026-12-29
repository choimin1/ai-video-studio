import os,sys,webbrowser,threading,getpass
if "--llm" in sys.argv:
    print("Optional live OpenAI summary. Only checked submissions send transcript text; charges may apply.")
    key=getpass.getpass("API key (hidden, not saved): ").strip()
    if not key.startswith("sk-"):raise SystemExit("Invalid key format")
    os.environ["OPENAI_API_KEY"]=key
    model=input("Model (Enter = gpt-6.1-terra): ").strip()
    if model:os.environ["VIDEO_LLM_MODEL"]=model
else:os.environ.pop("OPENAI_API_KEY",None)
import uvicorn
threading.Timer(1.3,lambda:webbrowser.open("http://127.0.0.1:3002")).start()
uvicorn.run("server:app",host="127.0.0.1",port=3002)
