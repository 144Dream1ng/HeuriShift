"""Rebuild the Korean research paper from PAPER.md (Windows Malgun Gothic)."""
from pathlib import Path
import re
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

BASE = Path(__file__).resolve().parent
OUT = BASE/"output/pdf/HeuriShift.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
for name, file in (("R","malgun"),("B","malgunbd")):
    fm.registerFont(TTFont(name,"C:/Windows/Fonts/"+file+".ttf"))
W,H=A4
L=49
A=W-2*L
navy="#142A41"
teal="#006D6B"
gray="#526779"
light="#EAF4F3"
url="https://github.com/144Dream1ng/HeuriShift"
c=Canvas(str(OUT),pagesize=A4,invariant=True)
c.setTitle("HeuriShift | 6×6 Rush Hour에서 A*의 탐색량과 실행 시간")
c.setAuthor("HeuriShift")
c.setCreator("HeuriShift")
def text(x,y,s,size=10,f="R",color=navy,right=False):
    c.setFillColor(HexColor(color))
    c.setFont(f,size)
    (c.drawRightString if right else c.drawString)(x,H-y,s.replace("−","-"))

def box(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)

def lines(s,size,font):
    out=[]
    row=""
    for w in s.split():
        nxt=(row+" "+w).strip()
        if fm.stringWidth(nxt,font,size)>A-2:
            out.append(row)
            row=w
        else:
            row=nxt
    return out+[row]

def graphic(page,y):
    if page==1:
        text(L,y+13,"두 주 평가의 평균 시간 차이와 95% 구간",10,"B")
        for i,(title,a,b,d,cap) in enumerate([
            ("비선형식 − H2",.115,.828,.351,.9),
            ("C 순환 큐 − C 힙",-.02901,-.00991,-.01804,.035)]):
            yy=y+40+i*29
            text(L,yy+3,title,9,"B")
            zero=L+242
            box(zero-111,yy,222,.5,"#C3D3D9")
            box(zero,yy-7,.7,14,gray)
            color=teal if d<0 else "#B4532C"
            box(zero+110*a/cap,yy-1,110*(b-a)/cap,2,color)
            box(zero+110*d/cap-3,yy-3,6,6,color)
            text(W-L,yy+3,("%+.3f ms"%d),10,"B",color,True)
        text(L,y+95,"가운데 세로선은 0이다. 왼쪽은 단축, 오른쪽은 증가를 나타낸다. 두 축의 범위는 각각 ±0.9ms와 ±0.035ms다.",8,"R",gray)
        return y+104
    if page==5:
        text(L,y+13,"각 층에서 H2가 작은 큐부터 검사한다.",10,"B")
        for i,t in enumerate(("F","F + 1","F + 2")):
            x=L+i*168
            box(x,y+24,159,23,teal if not i else navy)
            text(x+9,y+40,t,10,"B","#FFFFFF")
            for h in range(6):
                box(x+h*26.5,y+48,25.5,21,light)
                text(x+h*26.5+9,y+63,str(h),9,"B",teal)
        text(L,y+85,"F 층의 여섯 큐가 모두 비면 같은 공간을 F + 3에 할당한다.",9,"R",gray)
        return y+93
    return y

def page_draw(body,page,size,draw):
    y=70
    for block in re.split(r"\n\s*\n",body.strip()):
        block=block.strip()
        if block.startswith("|"):
            for i,line in enumerate(block.splitlines()):
                if i==1: continue
                cells=[x.strip() for x in line.strip("|").split("|")]
                if draw:
                    box(L,y,A,23,navy if i==0 else ("#F1F5F7" if i%2==0 else "#FBFCFD"))
                    for j,s in enumerate(cells):
                        x=L+9 if not j else L+A-10-(len(cells)-1-j)*A*(.72 if page==2 else .61)/(len(cells)-1)
                        text(x,y+15.5,s,9.1,"B" if not i else "R","#FFFFFF" if not i else navy,j>0)
                y+=23
            y+=12
        elif block.startswith("#"):
            level=block.split(" ")[0]
            title=block[len(level):].strip()
            fs={"#":23,"##":16,"###":12}[level]
            if y>70:y+=5
            if draw:
                assert fm.stringWidth(title,"B",fs)<A,title
                text(L,y+fs,title,fs,"B",teal if level=="###" else navy)
            y+=fs+13
        elif block.startswith(">"):
            if draw:
                box(L,y,A,34,light)
                box(L,y,3,34,teal)
                text(L+12,y+22,block[2:],10.5,"B",teal)
            y+=47
        else:
            links=re.findall(r"\[([^\]]+)\]\(([^)]+)\)",block)
            s=re.sub(r"\[([^\]]+)\]\([^)]+\)",r"\1",block)
            fs=9 if links else size
            top=y
            for line in lines(s,fs,"R"):
                if draw:text(L,y+fs,line,fs,"R",teal if links else navy)
                y+=fs*1.57
            if draw and links:
                for i,(label,u) in enumerate(links):
                    x=L+fm.stringWidth(s[:s.index(label)],"R",fs) if len(links)>1 else L
                    end=x+fm.stringWidth(label,"R",fs) if len(links)>1 else W-L
                    c.linkURL(u if u.startswith("https") else url+"/blob/main/"+u,
                              (x,H-y,end,H-top),relative=0)
            y+=10
    if page in (1,5):
        if draw: y=graphic(page,y+6)
        else: y+=110
    return y

for n,body in enumerate((BASE/"PAPER.md").read_text(encoding="utf-8-sig").split("\n---\n"),1):
    size=next(s/10 for s in range(112,88,-1) if page_draw(body,n,s/10,False)<784)
    text(L,36,"HEURISHIFT     /     RESEARCH PAPER",9,"B",teal)
    text(W-L,36,"A*    ·    RUSH HOUR     /     6 × 6",8,"B",gray,True)
    box(L,47,A,1,teal)
    print(n,size,round(page_draw(body,n,size,True)))
    box(L,797,A,.6,"#BBCAD0")
    text(L,814,"HeuriShift    /    144Dream1ng",8,"R",gray)
    text(W-L,814,f"{n:02}    /    07",9,"B",teal,True)
    c.showPage()
c.save()
