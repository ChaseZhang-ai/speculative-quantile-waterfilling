"""Draw README graphics with Pillow. Supply paths to regular and bold TrueType fonts."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parent
navy, mint, gray, coral = '#0B1930', '#54E2C1', '#ADBED5', '#FF977C'


def start(h):
    global img, d
    img = Image.new('RGB', (2400, 2*h), navy)
    d = ImageDraw.Draw(img)


def label(x, y, text, size, color='white', bold=False, anchor='lm'):
    font = ImageFont.truetype(sys.argv[2 if bold else 1], size*2)
    d.text((2*x, 2*y), text, font=font, fill=color, anchor=anchor)


def line(points, color, width=1):
    d.line([(round(x*2), round(y*2)) for x,y in points], fill=color, width=2*width)


start(310)
label(48, 48, 'SPECULATIVE DECODING     /     RESEARCH ARTIFACT     07', 17, mint, True)
label(46, 117, 'A Sharp Conditional-Mean', 50, bold=True)
label(46, 176, 'Overlap Frontier', 50, bold=True)
label(48, 256, 'How much acceptance can the mean proposal lose?', 25, gray)
for i in range(5):
    line([(785,254-i*50),(1145,254-i*50)], '#223652')
    line([(785+i*90,54),(785+i*90,254)], '#223652')
line([(785,254),(1145,54)],gray,2)
curve = [(785+360*a,254-200*(a*a+(1-a)**2/63)) for a in [i/640 for i in range(10,641)]]
d.polygon([(2*x,2*y) for x,y in curve], fill='#12434F')
line(curve,mint,4)
line([(968,153),(968,202)],coral,3)
label(785,30,'V = 64',17,gray,True)
label(1145,280,'Optimal overlap',17,gray,anchor='rm')
label(786,280,'0',17,gray)
label(1157,54,'1',17,gray)
img.save(out/'cover.png')

start(350)
label(42,42,'Loop throughput   /   TV-Temp minus KL-Temp',30,bold=True)
label(43,86,'GB300     •     tokens per second     •     paired 95% intervals',20,gray)
rows = [l.split('\t') for l in (out.parent/'results/tables.txt').read_text().splitlines()
        if '\tthroughput\t' in l]
def X(t):
    return 607+150*t
for t in range(-2,3):
    line([(X(t),122),(X(t),290)],gray if not t else '#28415B')
    label(X(t),315,str(t),19,gray,anchor='mm')
for i,row in enumerate(rows):
    y = 145+i*61
    val,lo,hi = map(float,row[4:7])
    c = mint if val>0 else coral
    label(43,y,['T = 0.5    p = 1.0','T = 1.0    p = 1.0','T = 1.0    p = 0.9'][i],23)
    line([(X(lo),y),(X(hi),y)],c,4)
    for x in [X(lo),X(hi)]:
        line([(x,y-9),(x,y+9)],c,2)
    d.ellipse((2*X(val)-16,2*y-16,2*X(val)+16,2*y+16),fill=c)
    label(1140,y,f'{val:+.3f}',28,c,True,'rm')
img.save(out/'throughput.png')
