"""Generate original synthetic, narrated QA footage; no music or external assets."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import subprocess, math, random
P=Path(__file__).resolve().parents[1]/"sample";P.mkdir(exist_ok=True)
W,H=960,540
font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
bold="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
scenes=[
("01 / ARRIVAL","A new city awakens.", "A new city awakens.",(20,35,67),(229,149,133)),
("02 / EXPLORATION","A train carries people forward.","A train carries people forward.",(25,64,61),(129,213,196)),
("03 / CONNECTION","Every street tells a story.","Every street tells a story.",(69,36,76),(254,180,117)),
("04 / TOMORROW","Tomorrow starts with curiosity.","Tomorrow starts with curiosity.",(18,38,87),(116,167,255))]
def call(a):subprocess.run([str(x) for x in a],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
for i,(tag,title,narr,top,bot) in enumerate(scenes):
    im=Image.new("RGB",(W,H));d=ImageDraw.Draw(im);rng=random.Random(112+i)
    for y in range(H):
        t=y/H;d.line((0,y,W,y),tuple(int(a*(1-t)+b*t) for a,b in zip(top,bot)))
    # distinct original skyline and graphic elements; deliberate hard cuts
    d.ellipse((680-90*i,70,850-90*i,240),fill=bot)
    for layer in range(3):
        col=tuple(int(c*(.68-.17*layer)) for c in top);x=-30
        while x<W:
            bw=rng.randrange(42,110);bh=rng.randrange(60,223)
            base=H-76+layer*35
            d.rectangle((x,base-bh,x+bw,base),fill=col)
            if layer==2:
                for wx in range(x+9,x+bw-5,16):
                    for wy in range(base-bh+12,base-12,19):
                        if rng.random()>.5:d.rectangle((wx,wy,wx+5,wy+8),fill=bot)
            x+=bw+rng.randrange(8,18)
    if i==1:
        d.rounded_rectangle((120,330,810,415),radius=28,fill=(27,35,45),outline=(187,221,217),width=3)
        for x in range(145,790,90):d.rounded_rectangle((x,343,x+64,382),radius=7,fill=(142,216,220))
    if i==2:
        for x in range(110,850,125):d.line((x,285,x,430),fill=(251,214,157),width=5);d.ellipse((x-9,276,x+9,294),fill=(255,235,195))
    if i==3:
        for _ in range(90):
            x=rng.randrange(W);y=rng.randrange(150);d.ellipse((x,y,x+2,y+2),fill=(210,229,255))
    d.rectangle((0,0,W,66),fill=(13,21,35));d.text((32,19),"CITY OF TOMORROW",font=ImageFont.truetype(bold,22),fill="white")
    d.text((720,22),tag,font=ImageFont.truetype(font,15),fill=(183,204,231))
    d.rectangle((0,H-89,W,H),fill=(13,21,35));d.text((32,H-64),title,font=ImageFont.truetype(bold,31),fill="white")
    png=P/f"frame-{i}.png";im.save(png)
    wav=P/f"voice-{i}.wav"
    call(["ffmpeg","-y","-v","error","-f","lavfi","-i",f"flite=text='{narr}':voice=slt","-af","apad","-t","4","-ar","16000",wav])
    call(["ffmpeg","-y","-v","error","-loop","1","-framerate","24","-i",png,"-i",wav,"-t","4","-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-c:a","aac","-ar","48000","-movflags","+faststart",P/f"part-{i}.mp4"])
(P/"concat.txt").write_text("".join(f"file 'part-{i}.mp4'\n" for i in range(4)))
call(["ffmpeg","-y","-v","error","-f","concat","-safe","0","-i",P/"concat.txt","-c","copy",P/"demo.mp4"])
(P/"reference.srt").write_text("\n\n".join(f"{i+1}\n00:00:{4*i:02d},000 --> 00:00:{4*i+3:02d},800\n{x[2]}" for i,x in enumerate(scenes))+"\n",encoding="utf-8")
for pat in ("part-*.mp4","voice-*.wav","frame-*.png","concat.txt"):
 for p in P.glob(pat):p.unlink()
print("Original 4-scene test video created.")
