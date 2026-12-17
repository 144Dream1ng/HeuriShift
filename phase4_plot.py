"""Dependency-free vector plots of the recorded losses and distance strata."""
import csv
from html import escape
from math import ceil
from pathlib import Path
import sys


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot(folder):
    history = rows(folder/"training.csv")
    errors = rows(folder/"accuracy.csv")
    best = min(history,key=lambda r:float(r["val_mse"]))
    best_epoch = int(best["epoch"])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="540" viewBox="0 0 1240 540">',
           '<rect width="1240" height="540" fill="#f5f7fa"/>',
           '<style>text{font-family:"Malgun Gothic",sans-serif;font-variant-numeric:tabular-nums}</style>']

    def text(x,y,s,size=14,color="#43536a",weight=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def line(x,y,u,v,color="#dde4ed",dash="none"):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-dasharray="{dash}"/>')

    def chart(left,title,series,ticks,first,step,note,highlight=False):
        svg.append(f'<rect x="{left}" y="78" width="585" height="436" rx="14" fill="white"/>')
        text(left+24,117,title,20,"#12253e",700)
        top,bottom = 184,425
        x0 = left+56
        end = len(series[0][2])-1+first
        max_y = max(1,ceil(max(max(s) for _,_,s in series)/(step*4)))*step*4
        def x(i):
            return x0+499*(i-first)/(end-first)
        def y(v):
            return bottom-(bottom-top)*v/max_y
        if highlight:
            svg.append(f'<rect x="{x(12.5)}" y="{top}" width="{x(end)-x(12.5)}" height="{bottom-top}" fill="#fff4e6"/>')
            text(x(13),top+22,"학습 범위 밖",13,"#9b530b",700)
        else:
            line(x(best_epoch),top,x(best_epoch),bottom,"#7d8daa","4 3")
        for j in range(5):
            v = j*max_y/4
            line(x0,y(v),x(end),y(v))
            text(x0-10,y(v)+5,f"{v:g}",13,anchor="end")
        for i in ticks:
            text(x(i),bottom+24,i,13,anchor="middle")
        for j,(name,color,values) in enumerate(series):
            start = left+28+j*171
            svg.append(f'<rect x="{start}" y="143" width="18" height="4" rx="2" fill="{color}"/>')
            text(start+25,150,name,14,color,700)
            points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i,v in enumerate(values,first))
            svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.6" stroke-linejoin="round" fill="none"/>')
            for i,v in enumerate(values,first):
                radius = 4.5 if not highlight and i==best_epoch and j==1 else 2.1
                svg.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="{radius}" fill="{color}"><title>{name} · {i} · {v:.4f}</title></circle>')
        text(left+24,488,note,14)

    text(28,49,"6×6 러시 아워   /   ResNet 학습과 검증 오차",25,"#12253e",700)
    blue,orange,green = "#205bb5","#bf4b15","#007b6a"
    n = len(history)
    chart(24,"학습 회차별 평균제곱오차 (MSE)",
          [("학습",blue,[float(r["train_mse"]) for r in history]),
           ("검증 표본",orange,[float(r["val_mse"]) for r in history])],
          sorted(set([1,*range(4,n,4),n])),1,.25,
          f"검증 표본 32,768개  ·  최소 MSE {float(best['val_mse']):.3f}  ·  {best_epoch}회차 선택")
    def curve(h):
        return [float(r["mae"]) for r in errors if r["h"]==h and r["scope"].startswith("d")]
    chart(631,"실제 최단거리별 평균절대오차 (MAE)",
          [("H4",green,curve("H4")),("ResNet 원출력",blue,curve("raw")),
           ("ResNet 탐색용",orange,curve("ResNet"))],
          range(0,28,3),0,1,"가로축은 실제 이동 횟수  ·  세로축은 오차의 평균 크기(회)",True)
    (folder/"curves.svg").write_text("\n".join(svg+["</svg>"]),encoding="utf8")


if __name__=="__main__":
    plot(Path(sys.argv[1]))
