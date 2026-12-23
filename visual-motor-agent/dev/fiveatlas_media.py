"""Task 00402. Three comparisons and a checkpoint walkthrough, using only recorded values."""

import imageio_ffmpeg
from PIL import Image

from draws_media import BAD, GOOD, INK, NOTE, PALE, Page, SIZE
from five_media import SLOTS
from livefive_media import chart


def overview(data, section, title, detail):
    p = Page()
    p.text(28, 27, "VM 00387     /     "+section, 14, GOOD, True)
    p.text(932, 27, "Five independent Transformers", 15, NOTE, True, "rm")
    p.text(28, 68, title, 25, INK, True)
    p.text(28, 108, detail, 15, NOTE)
    return p


def cases(data, seed):
    ordinary, pause, sparse = {324:(372,376,377), 321:(373,379,381), 395:(380,380,383)}[seed]
    return (("Every tick", data[ordinary,"Quarter"]),
            ("Pause on loss", data[pause, "Cool" if seed == 395 else "Quarter"]),
            ("One per decision", data[sparse,"Quarter"]))


def low(r, k):
    return min(q["auto"][k] for q in r["scores"] if k in (0,3,4) or q["t"] >= r["late"])


def comparison(data):
    p = overview(data, "01     /     UNANNOUNCED CHANGES", "Which updates preserved the old skills?",
                 "All three schedules need over 25% less prediction error to switch. Each recording lasts 48,000 ticks.")
    for x, name in zip([28,107,319,420,513,596,679,762,845,929],
                       ["Seed","Updates","Count","Switches","A","D","Joint","Food","Kept A","Result"]):
        p.text(x,149,name,14,NOTE,True,"lm" if x < 300 else "rm")
    for i, seed in enumerate((324,321,395)):
        for j, (name,r) in enumerate(cases(data,seed)):
            y = 182+i*109+31*j
            if j == 1:
                p.box(22,y-14,938,y+14,PALE)
            if not j:
                p.text(28,y,str(seed),16,INK,True)
            p.text(107,y,name,15,INK)
            p.text(319,y,f'{r["updates"]:,}',15,INK,False,"rm")
            p.text(420,y,f'{r["switches"]:,}',15,INK,False,"rm")
            for k, threshold in enumerate((80,80,60,45)):
                s = low(r,k)
                p.text(513+83*k,y,f"{s:.1f}",16,BAD if s<threshold else INK,True,"rm")
            p.text(845,y,str(len(r["persistent"])),16,INK,False,"rm")
            p.text(929,y,"Pass" if r["pass"] else "Miss",15,GOOD if r["pass"] else BAD,True,"rm")
    p.text(28,504,"Scores are minimum open accuracy in percent. A and food cover every reading. D and joint start at 24k.",15)
    p.text(28,533,"Kept A counts individual models with at least 80% A at every check. Any missed requirement counts as a miss.",14,NOTE)
    p.text(28,568,"Same pretraining and open test. The high-loss threshold was chosen on 324. Recording 395 came last.",14,NOTE)
    return p


def legend(p, y):
    for i,c in enumerate(SLOTS):
        x = 28+83*i
        p.box(x,y-7,x+14,y+7,c)
        p.text(x+21,y,f"T{i+1}",15,INK,True)


def long_runs(data):
    p = overview(data,"02     /     KNOWN EPISODE STARTS","Did the original letter models survive the long gap?",
                 "T1 learned A and T2 learned D before 240,000 motion ticks. Colors show the writer for each episode.")
    legend(p,151)
    p.text(930,151,"Open scores at 288k, before A returned",15,NOTE,True,"rm")
    x0, x1 = 162,615
    labels = [(0,"A"),(48,"D"),(96,"Discs"),(576,"A"),(600,"D")]
    for j,(start,name) in enumerate(labels):
        end = labels[j+1][0] if j+1<len(labels) else 624
        p.text(x0+(x1-x0)*(start+end)/1248,195,name,13,NOTE,True,"mm")
    for x,label in zip((683,757,841,928),("T1 A","T2 D","Bank A","Bank D")):
        p.text(x,195,label,14,NOTE,True,"rm")
    for j,(n,name,display) in enumerate(((374,"Quarter","25%"),(374,"Ten","10%"),
                                         (386,"Fresh","10% / 25%"),(386,"Half","10% / 50%"))):
        r = data[n,name]
        y = 235+63*j
        p.text(28,y,display,16,INK,True)
        writers = r["writers"]
        for i,k in enumerate(writers):
            p.box(x0+(x1-x0)*i/624,y-14,x0+(x1-x0)*(i+1)/624,y+14,SLOTS[int(k)-1])
        for t,_ in labels[1:]:
            x = x0+(x1-x0)*t/624
            p.box(x-.5,y-17,x+.5,y+17,"#ffffff")
        q = next(z for z in r["scores"] if z["t"] == 288000)
        values = [q["models"][0][0],q["models"][1][1],*q["auto"][:2]]
        for x,v in zip((683,757,841,928),values):
            p.text(x,y,f"{v:.1f}",16,GOOD if v >= 80 else BAD,True,"rm")
    p.text(28,487,"Two margins mean 10% for an unused challenger and the second threshold for a previously trained one.",15)
    p.text(28,522,"All four policies also use the same high-error alarm. Bank scores use the minimum-error open reader.",15,NOTE)
    p.text(28,558,"Each of the 624 decisions uses 24 observed frames. The writer then receives 469 updates.",15,NOTE)
    return p


def detail(data, seed, index):
    rows = cases(data,seed)
    t = rows[0][1]["scores"][index]["t"]
    p = overview(data,"03     /     INDIVIDUAL MODELS",f"Recording {seed}     /     {t:,} ticks",
                 "Forced scores for each Transformer. The bank chooses separately using 24 observed frames per question.")
    for j,(name,r) in enumerate(rows):
        x = 28+j*309
        q = r["scores"][index]
        p.box(x,142,x+284,191,PALE)
        p.text(x+12,166,name,17,INK,True)
        p.text(x+271,166,f'vm-{r["n"]:05}',13,NOTE,True,"rm")
        for i,k in enumerate(("A","D","Food")):
            p.text(x+120+i*73,217,k,14,NOTE,True,"rm")
        for i,m in enumerate([*q["models"],q["auto"]]):
            y = 254+i*42
            if i < 5:
                p.box(x+4,y-6,x+16,y+6,SLOTS[i])
                p.text(x+22,y,f"T{i+1}",15,INK,True)
            else:
                p.box(x,y-18,x+284,y+18,PALE)
                p.text(x+4,y,"Bank",15,INK,True)
            for k,(value,floor) in enumerate(((m[0],80),(m[1],80),(m[3],45))):
                p.text(x+120+k*73,y,f"{value:.1f}",17,GOOD if value>=floor else NOTE,True,"rm")
        p.text(x+4,509,f'Bank joint   {q["auto"][2]:.2f}%',16,INK,True)
    p.text(28,566,"Green meets the skill threshold. D and joint are required from 24k. All values are observed percentages.",14,NOTE)
    return p


def render(records, out):
    data = {(r["n"],r["arm"]):r for r in records}
    pages = [comparison(data),long_runs(data),detail(data,395,-1)]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages,out/"images"/"accuracy.png")
    fps = 12
    path = out/"videos"/"forecast.mp4"
    movie = imageio_ffmpeg.write_frames(str(path), SIZE, fps=fps, codec="libx264", quality=None,
                                        output_params=["-crf","14","-preset","veryfast","-threads","2",
                                                       "-movflags","+faststart"])
    movie.send(None)
    try:
        def hold(p, seconds):
            frame = p.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
            for _ in range(seconds*fps):
                movie.send(frame)
        hold(pages[0],9)
        for seed in (324,321,395):
            for i in range(9):
                hold(detail(data,seed,i),3)
        hold(pages[1],9)
        hold(pages[0],9)
    finally:
        movie.close()
