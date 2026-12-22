"""Deterministic, non-photographic test fixtures. No real people."""
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFilter

ROOT=Path(__file__).resolve().parent
def draw(person,cam):
    rnd=random.Random(person*13+cam)
    colors=["#aa413f","#468573","#d9a840","#386199","#4a4154","#c5c7bc","#c47a4a","#7570aa"]
    outfit=random.Random(person)
    shirt=outfit.choice(colors)
    pants=outfit.choice(["#19374f","#5c5e62","#bb9867","#293044"])
    accent=outfit.choice(colors)
    bg=["#a7b2bb","#c3b5a4","#929d9e","#bab8bc"][cam]
    im=Image.new("RGB",(128,256),bg)
    d=ImageDraw.Draw(im)
    for x in range(0,128,36):
        d.line((x,0,x,185),fill="#ffffff",width=1)
    d.rectangle((0,185,128,256),fill="#899198")
    x=64+rnd.randint(-12,12)
    d.ellipse((x-43,226,x+44,241),fill="#636e76")
    for side in [-1,1]:
        y=225+rnd.randint(-7,7)
        foot=x+side*rnd.randint(12,29)
        d.line((x+side*11,134,foot,y),pants,19)
        d.rounded_rectangle((foot-12,y-5,foot+11,y+7),4,"#232934")
        d.line((x+side*23,67,x+side*34,114,x+side*29,147),shirt,13)
        d.ellipse((x+side*29-6,143,x+side*29+6,158),"#c18a69")
    d.rounded_rectangle((x-25,54,x+25,143),9,shirt)
    for i in range(person%4):
        d.rectangle((x-24,80+i*14,x+24,85+i*14),accent)
    d.ellipse((x-17,16,x+17,57),"#be9175")
    d.pieslice((x-19,12,x+19,48),180,360,"#333137")
    if person%3:
        d.line((x-22,59,x+20,118), "#212832", 5)
        d.rounded_rectangle((x+1,106,x+29,137),4,accent)
    if cam==2:
        d.rectangle((0,154,127,177),"#525c67")
    if cam==3:
        im=im.filter(ImageFilter.GaussianBlur(2.2))
    return im

def generate():
    for i in range(64):
        for cam in range(4):
            group="train" if i<32 else "val" if i<48 else "test"
            folder=ROOT/"demo"/group
            folder.mkdir(exist_ok=True,parents=True)
            draw(i,cam).save(folder/f"{i:04}_c{cam+1}_01.png")

if __name__=="__main__":
    generate()
