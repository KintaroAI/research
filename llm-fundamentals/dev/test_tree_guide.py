"""Synthetic verified-schema fixtures. All files disappear on test completion."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

if __package__:
    from . import tree_guide as g
else:
    import tree_guide as g


def names(medium, far):
    # A correct pair has the diagonal scores higher than the alternatives.
    scores = [[[ -1., -2.],[-2., -1.]] if j < wins else [[-2.,-1.],[-1.,-2.]]
              for wins in (medium,far) for j in range(128)]
    return dict(scores=scores,medium=dict(n=128,both=medium,correct_bits=10.51),
                far=dict(n=128,both=far,correct_bits=12.28))


def fold(decision="negative", quality=False):
    records,contrasts,timings,work = {},{},{},{}
    for k,slots in [(8,10_512_384),(32,14_327_808),(64,19_415_040)]:
        for a in ("Fold","Uniform"):
            work[a+str(k)] = dict(total=dict(slots=slots),dense=134_234_112)
    work["Unit32"] = work["Fold32"]
    for i,s in enumerate(g.SEEDS):
        target = .79 if quality else .86
        gain = .002 if decision=="negative" and i else .01
        ci = [-.001,.014] if decision=="inconclusive" and i else [gain/2,gain*2]
        contrasts[s] = dict(contrasts={"Fold32-Uniform32":dict(gain=gain,ci=ci,passed=gain>=.005 and ci[0]>0)})
        options = records[s] = {}
        speeds = {}
        for a in ("Dense","Search","MeanMass",*work):
            loss = {"Dense":.75,"Fold32":target,"Uniform32":target+gain}.get(a,.8100)
            pair = names(100 if a=="Dense" else 88 if quality else 76,119-i)
            pair["slots"] = work[a]["total"]["slots"] if a in work else 0
            pair["text"] = dict(windows=[loss]*32,bpb=loss)
            options[a] = pair
            speeds[a] = dict(speedup=1.2 if a.startswith('Uniform') else .8)
        timings[s] = dict(summary=speeds)
    return dict(records=records,timings=timings,costs={"8192":work},
                summary=dict(decision=decision,starts=contrasts,joint=dict(Fold32=quality)))


def place(decision="negative"):
    records,comparisons,starts = {},{},{}
    for i,s in enumerate(g.SEEDS):
        far = [41+i,85,91+i]
        if decision=="negative" and i:
            far[1] = 49
        if decision=="inconclusive":
            far = [45,45,45]
        e,p,l = far
        ci = [.05,.5] if l!=e else [-.05,.05]
        starts[s] = dict(qualified=l>=80 and l-e>=20,added=l-e,phase_gain=p-e,
                        fraction=(p-e)/(l-e) if l!=e else None,lower=ci[0],
                        passed=5*(p-e)>=4*(l-e) and ci[0]>0,key=dict(medium=True,far=False))
        key = "Dense-"+s
        comparisons[key] = {"far":{"Phase-Early":dict(ci=ci),"new_late":l-e,"shared_rescues":p-e}}
        records[key] = {view:names(100,count) for view,count in zip(("Early","Phase","Late"),far)}
        records["Key-"+s] = {v:names(85,32) for v in ("Early","Phase","Late")}
    return dict(records=records,comparisons=comparisons,summary=dict(starts=starts,decision=decision))


def visual(success=True):
    results = {}
    for i,light in enumerate(("Clean","Single","Paired")):
        values = results[light] = {}
        for arm,stored,point,mixed in (("Index",3700,26,54),("Stream",3550,200,190),
                                     ("Zlib",4420,4424,4424),("Full",12200,39,142)):
            values[arm] = dict(file_bytes=stored*1152,exact_pixels=1152*64**3,
                               touch=dict(point=dict(count=9216,mean=point+i),all=dict(count=13824,mean=mixed+i)),
                               seconds=dict(queries=.25))
    reads = {k:{v:dict(mean_saved=item["touch"][v]["mean"]-results["Paired"]["Index"]["touch"][v]["mean"])
                for v in ("all","point")} for k,item in results["Paired"].items() if k!="Index"}
    comparison = dict(smaller=1152 if success else 1151,minimum_saved=1 if success else -1,reads=reads)
    return dict(results=results,comparisons={"Paired":comparison},decision="success" if success else "negative")


def archive(root,n,record,verified=True):
    path = root/(("v" if n>=400 else "")+str(n))/g.RUNS[n]
    path.mkdir(parents=True,exist_ok=True)
    setup = path/"setup.json"
    setup.write_text('{"synthetic":true}')
    obj = json.dumps(dict(record,setup=g.digest(setup)))
    (path/"scores.json").write_text(obj)
    if verified:
        (path/"verified.json").write_text(obj)
    return path


def requests(passed=True):
    results,starts = {},{}
    for i,s in enumerate(g.SEEDS):
        arms = results[s] = {}
        counts = {"Dense":(97,41,3.695),"Base":(13,17,5.100),"Ask4":(90,26,9.391),
                  "Last4":(110,56,2.455),"WideLast4":(110,4,2.456),"Stale4":(14,16,5.1),
                  "Late4":(87,18,5.2),"KeyDense":(28,17,10.15)}
        for arm,(med,far,bits) in counts.items():
            rec = arms[arm] = {}
            for gap,n in (("medium",med),("far",far)):
                rec[gap] = {"all":dict(n=128,both=n-i,initial_bits=1.,suffix_bits=bits-1,correct_bits=bits)}
        start = starts[s] = dict(ask=90-i,dense=97-i)
        for arm,(med,_,_) in counts.items():
            start[arm] = dict(added=max(0,90-med),lost=max(0,med-90),ci=[.02,.1])
        if not passed and i:
            start["Base"]["ci"][0]=-.01
    return dict(results=results,summary=dict(starts=starts,decision="success" if passed else "negative"))


def budget(decision="negative",practical=True):
    results,checks,contrasts = {},{},{}
    for b in (4,8,16,32,64):
        for kind,n in (("Early",10),("ChildTransferRise",9),("ChildRise",26),("Window",29)):
            if kind=="Window" and b!=16:
                continue
            if b==64 and kind=="Early":
                n=87
            if b==16:
                n={"Early":70 if decision!="negative" else 85,"ChildTransferRise":65,
                   "ChildRise":81,"Window":71}[kind]
            effect = 1.8 if practical else 1.5
            key = kind+str(b)
            results[key] = dict(strict=n,memory=dict(median=effect),coverage=dict(all_four=n+2),
                                cost=dict(read_bytes=b*1024+5024,exact_read_bytes=b*1024))
            checks[key] = dict(count=n>=74,influence=practical,practical=practical and n>=74)
    for arm in ("Early16","ChildTransferRise16","ChildRise4"):
        n=results[arm]["strict"]
        lo=-.02 if n>=81 or decision=="inconclusive" else .01
        shared=min(81,n)-4
        contrasts["ChildRise16-"+arm] = dict(strict=dict(gain=(81-n)/128,ci=[lo,.5],
                                                        shared=shared,won=81-shared,lost=n-shared))
    return dict(rows=[{}]*128,references={"Oracle4":dict(strict=92,memory=dict(median=2.))},
                results=results,checks=checks,contrasts=contrasts,decision=decision)


def front(decision="negative",practical=True):
    records,timings,starts = {},{},{}
    budgets = {"2048":{},"8192":{}}
    for t,x in budgets.items():
        for arm in ("Front64","Back64","Fold64","Fold96","Fold128"):
            x[arm] = dict(total=dict(slots=int(t)*(400 if arm.endswith("64") else 600),
                                     padded=128,rectangles=6192))
    for i,s in enumerate(g.SEEDS):
        rows = records[s] = {}
        measured = {}
        for arm in ("Dense",*budgets["8192"]):
            bits = .75 if arm=="Dense" else .79 if arm=="Front64" else .81
            if i and arm=="Back64" and decision=="negative":
                bits=.792
            values=rows[arm]=names(100 if arm=="Dense" else 80,18 if arm!="Dense" else 40)
            if arm!="Dense":
                values["slots"]=budgets["8192"][arm]["total"]["slots"]
            values["text"]=dict(bpb=bits,windows=[bits]*32)
            rate = 1. if arm=="Dense" else 1.29
            if arm=="Front64" and i and not practical:
                rate=1.249
            measured[arm]=dict(speedup=rate)
        timings[s]=dict(summary=measured)
        changes=starts[s]=dict(contrasts={})
        for arm in ("Back64","Fold64"):
            delta=rows[arm]["text"]["bpb"]-rows["Front64"]["text"]["bpb"]
            lo=-.01 if i and decision=="inconclusive" else .001
            changes["contrasts"]["Front64-"+arm]=dict(gain=delta,ci=[lo,.03])
    joint={k:k=="Front64" and practical for k in budgets["8192"]}
    return dict(summary=dict(starts=starts,joint=joint,decision=decision),records=records,timings=timings,costs=budgets)


def last(passed=True):
    results,starts,text,changes = {},{},{},{}
    for i,s in enumerate(g.SEEDS):
        items = results[s] = {}
        reports = starts[s] = {}
        for a,m,f in (("Dense",100,95),("Last4",90,79),("Base",25,12),("Ask4",37,33),("WideLast4",90,8)):
            rec=items[a]=names(m,f)
            for gap,win in (("medium",m),("far",f)):
                rec[gap].update(correct_bits=2.-win/128,unshifted={"both":win-3})
        for gap in ("medium","far"):
            n=items["Last4"][gap]["both"]
            d=items["Dense"][gap]["both"]
            lo=-.01 if not passed and i and gap=="far" else .01
            status=reports[gap]=dict(last=n,dense=d,passed=lo>0)
            for a,obj in items.items():
                if a=="Last4":
                    continue
                count=obj[gap]["both"]
                status[a]=dict(won=max(0,n-count),lost=max(0,count-n),shared=min(count,n),ci=[lo,.8])
        measured = text[s] = {}
        delta = changes[s] = {}
        for a,b in (("Dense",.77),("Base",.8),("Global",.94),("Wide",.86),("Auto",.801),("Delay64",.794)):
            measured[a]=dict(all=dict(n=32*8192,bpb=b,error=.17),
                automatic=dict(n=2048,bpb=.927 if a in ("Global","Auto") else b,error=.15),
                remaining=dict(n=32*8192-2048,bpb=.8 if a in ("Auto","Base") else b,error=.16))
            delta[a]=dict(delta_bpb=b-.8)
    return dict(results=results,summary=dict(starts=starts,decision="success" if passed else "negative"),
                text=text,changes=changes)


def reopen(far_miss=None,medium_miss=False):
    """A boundary pass on each gap, or an isolated failure on start 1462."""
    results,starts = {},{}
    for i,s in enumerate(g.SEEDS):
        near = 85-int(i and medium_miss)
        far = 80-int(i and far_miss=="recall")
        rows=results[s]={"Last4":names(near,far),"Base":names(90,18),"Dense":names(95,100)}
        if i and far_miss=="cost":
            # Make every far spelling more expensive, keeping all preferences intact.
            for raw in rows["Last4"]["scores"][128:]:
                for pair in raw:
                    pair[:] = [v-1 for v in pair]
        by_gap = starts[s] = {}
        for gap,offset in (("medium",0),("far",128)):
            for row in rows.values():
                sub = row["scores"][offset:offset+128]
                row[gap]["correct_bits"] = -sum(a+d for ((a,b),(c,d)) in sub)/256
            last,base,dense = (rows[a][gap]["both"] for a in ("Last4","Base","Dense"))
            cost = rows["Last4"][gap]["correct_bits"]-rows["Base"][gap]["correct_bits"]
            lo = 0 if gap=="far" and i and far_miss=="gain" else .1 if gap=="far" else -.1
            gates = (dict(recall=last>=80,gain=lo>0,cost=cost<0)
                     if gap=="far" else dict(preserve=last>=85))
            by_gap[gap] = dict(last=last,base=base,dense=dense,gates=gates,passed=all(gates.values()),
                Base=dict(won=max(0,last-base),lost=max(0,base-last),shared=min(last,base),ci=[lo,.8]),
                cost={"Base":{"correct":dict(delta_bits=cost)}})
    return dict(results=results,summary=dict(starts=starts,far="negative" if far_miss else "success",
                medium="negative" if medium_miss else "success",
                decision="negative" if far_miss or medium_miss else "success"))


def blend(scenario="narrow",previous=None):
    previous = previous or reopen()
    shares = dict(Base=0.,Mix01=.01,Mix10=.10,Mix50=.50,Last4=1.,Swap10=.10)
    results,starts = {},{}
    for i,s in enumerate(g.SEEDS):
        rows = results[s] = {}
        old = previous["results"][s]
        far = 80+i if scenario=="full" else 40+i
        if scenario=="none" or (scenario=="threshold" and i):
            far = 39
        medium = 84 if scenario=="medium" and i else 85
        for arm in (*shares,"Dense"):
            cells = rows[arm] = {}
            for gap in ("medium","far"):
                base = old["Base"][gap]
                if arm in old:
                    n,bits = old[arm][gap]["both"],old[arm][gap]["correct_bits"]
                else:
                    n,bits = {"Mix01":(20,1.81),"Mix50":(60,1.7),"Mix10":(far,1.72+i*.01),
                              "Swap10":(9,2.08)}[arm]
                    if gap=="medium" and arm=="Mix10":
                        n,bits = medium,1.38
                    if arm=="Mix10" and gap=="far" and i and scenario=="cost":
                        bits=base["correct_bits"]
                diff=n-base["both"]
                lower=0. if i and scenario=="gain" else diff/128-.05
                cells[gap]=dict(n=128,both=n,correct_bits=bits,correct_delta=bits-base["correct_bits"],
                                shared=min(base["both"],n),won=max(0,diff),lost=max(0,-diff),ci=[lower,.8])
        starts[s]=dict(passed=(not i and scenario!="none") or scenario in ("narrow","full"),
                       full=scenario=="full")
    summary=dict(starts=starts,decision="success" if scenario in ("narrow","full") else "negative",
                 full="success" if scenario=="full" else "negative")
    return dict(results=results,summary=summary,shares=shares)


def earlier(root):
    """Only the older fields necessary to exercise the complete renderer."""
    archive(root,195,dict(fits={a+"-"+s:dict(stats=[{}, {}, dict(n=128,both=35)])
                               for a in ("Dense","Tree","Erased") for s in g.SEEDS}))
    archive(root,200,dict(results={a:dict(strict=n,cost=dict(mean=870))
                        for a,n in zip(("Raw","Children","Ordered","Oracle","Random"),(94,64,0,92,0))}))
    names205=("QueryPool","QueryFixed","Time16")
    q={a:dict(quality=dict(retained=5,late=.2)) for a in names205}
    archive(root,205,dict(pairs={a:dict(distractors=64) for a in names205},
                          cases={"report-"+s:dict(arms=q) for s in g.SEEDS}))
    arms={k:dict(rms=1.,tail=1.,ordinary=1.)
          for k in ("Time8","Tuned","Static","Shallow","Random","Reverse","UnionOracle")}
    archive(root,208,dict(records={s:dict(results=arms) for s in g.SEEDS}))
    tests=("Dense","LocalBase","LocalAsk","LocalStale","LocalLate","SearchBase","SearchAsk","SearchStale")
    archive(root,212,dict(results={s:{a:names(90,20) for a in tests} for s in g.SEEDS},
                          summary={"decision":"success"}))
    archive(root,487,dict(results={a:{"all":dict(complete=[288,288])} for a in ("Adaptive","Fixed")}))
    archive(root,488,dict(results={c:{a:{"all":dict(complete=[100,288])}
                          for a in ("Raw","Median","Balanced","Mask","Random")}
                          for c in ("Clean","Single","Paired")}))


def page(kind,data=None):
    """Build in memory with only synthetic files, or explicitly pass an archive for integration."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        missing = root/"missing"
        if kind=="real":
            if data is None:
                raise ValueError("An archive is required to run the optional real-data smoke test")
            return g.render(Path(data),f202=missing,f214=missing)
        earlier(root)
        verified = kind!="pending"
        verdict = kind if verified else "success"
        archive(root,219,requests(kind=="success"),verified)
        archive(root,220,fold(verdict,kind=="success"),verified)
        archive(root,221,place(verdict),verified)
        archive(root,222,budget(verdict,kind=="success"),verified)
        archive(root,223,front(verdict,kind=="success"),verified)
        archive(root,224,last(kind=="success"),verified)
        bridge = reopen("cost" if kind=="negative" else None,kind=="inconclusive")
        archive(root,225,bridge,verified)
        mix = {"success":"full","negative":"cost"}.get(kind,"narrow")
        archive(root,226,blend(mix,bridge),verified)
        archive(root,489,visual(kind=="success"),verified)
        html = g.render(data=missing,batch=root)
        return html.replace("<main>","<main><strong>Test fixtures only</strong>")


class GuideTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.empty = self.folder/"absent"

    def src(self):
        return g.Sources(self.empty,self.folder)

    def test_missing_study_never_reads_scores(self):
        for n,make,panel in ((220,fold,g.fold_panel),(221,place,g.place_panel),(222,budget,g.budget_panel),
                             (223,front,g.front_panel),(224,last,g.last_panel),
                             (225,reopen,g.reopen_panel),(226,blend,g.blend_panel),
                             (489,visual,g.index_panel)):
            path = archive(self.folder,n,make(),False)
            (path/"scores.json").write_text('invalid')
            (path/"summary.json").write_text('invalid')
            self.assertEqual(panel(self.src()),"")
            archive(self.folder,n,make())
            (path/"setup.json").write_text('tampered')
            with self.assertRaises(ValueError):
                panel(self.src())

    def test_fold_quality_is_separate(self):
        for d,text in (("success","beat equal spacing"),("inconclusive","too uncertain"),
                       ("negative","missed the required advantage")):
            for quality in (True,False):
                archive(self.folder,220,fold(d,quality))
                html = g.fold_panel(self.src())
                self.assertIn(text,html)
                self.assertEqual("Fold32 met both quality targets" in html,quality)
                self.assertEqual("beat equal spacing" in html,d=="success")
                self.assertIn("10.7%",html)
                self.assertIn('Fold met both quality targets on both starts' if quality else
                              'Fold missed at least one quality target on both starts',html)
                self.assertIn("0.80 / 0.80×",html)

    def test_fold_contradictions(self):
        data = fold()
        data["summary"]["decision"] = "success"
        archive(self.folder,220,data)
        with self.assertRaises(ValueError):
            g.fold_panel(self.src())
        data = fold()
        data["costs"]["8192"]["Uniform8"]["total"]["slots"] -= 1
        archive(self.folder,220,data)
        with self.assertRaises(ValueError):
            g.fold_panel(self.src())

    def test_place_decisions_and_missing_effect(self):
        for d,text in (("success","reproduced at least 80%"),("negative","fell short of explaining"),
                       ("inconclusive","conditions for testing")):
            archive(self.folder,221,place(d))
            html = g.place_panel(self.src())
            self.assertIn(text,html)
            self.assertEqual("reproduced at least 80%" in html,d=="success")
            self.assertIn("0 of 2 for long",html)
            if d=="inconclusive":
                self.assertIn("+0 / +0",html)
                self.assertNotIn("None",html)
        data = place()
        data['records']['Key-1461']['Late']['medium']['both'] -= 1
        archive(self.folder,221,data)
        with self.assertRaises(ValueError):
            g.place_panel(self.src())

    def test_misleading_same_count(self):
        data = place("success")
        dense = data["records"]["Dense-1461"]
        # Preserve the win count, while changing which stories get won.
        scores = dense["Phase"]["scores"]
        scores[170],scores[250] = scores[250],scores[170]
        archive(self.folder,221,data)
        with self.assertRaises(ValueError):
            g.place_panel(self.src())
        data["comparisons"]["Dense-1461"]["far"]["shared_rescues"] -= 1
        archive(self.folder,221,data)
        self.assertIn("43 of 50",g.place_panel(self.src()))

    def test_trained_key(self):
        for passed in (True,False):
            archive(self.folder,219,requests(passed))
            html = g.request_panel(self.src())
            self.assertIn('value="219" selected',html)
            self.assertIn('2.455 / 2.455 bits per correct name',html)
            self.assertIn('110 / 109 of 128',html)
            self.assertIn('4 / 3 versus 56 / 55',html)
            self.assertEqual("Ask4 passed the test" in html,passed)
            self.assertEqual(html.count('class="focus-row"'),2)
        d = requests()
        d["results"]["1461"]["Last4"]["medium"]["all"]["suffix_bits"] += 1.
        archive(self.folder,219,d)
        with self.assertRaises(ValueError):
            g.request_panel(self.src())

    def test_disjoint_reads(self):
        for kind,phrase in (("negative","failed to beat"),("inconclusive","too uncertain"),("success","beat both controls")):
            for practical in (True,False):
                archive(self.folder,222,budget(kind,practical))
                html=g.budget_panel(self.src())
                self.assertIn(phrase,html)
                self.assertEqual("passed both targets" in html,practical)
                self.assertIn("kept 22 and lost 4",html)
                self.assertIn("81 of 128 pairs",html)
        f=budget()
        f["contrasts"]["ChildRise16-ChildRise4"]["strict"]["shared"]-=1
        archive(self.folder,222,f)
        with self.assertRaises(ValueError):
            g.budget_panel(self.src())

    def test_front(self):
        for kind,phrase in (("success","cleared the required gain"),("negative","missed the required gain"),
                            ("inconclusive","too uncertain")):
            for practical in (True,False):
                archive(self.folder,223,front(kind,practical))
                html=g.front_panel(self.src())
                self.assertIn(phrase,html)
                self.assertEqual("No reader met all three" in html,not practical)
                self.assertIn("Front64 won 18 / 18",html)
        f=front()
        f["costs"]["2048"]["Back64"]["total"]["padded"]+=1
        archive(self.folder,223,f)
        with self.assertRaises(ValueError):
            g.front_panel(self.src())
        f=front()
        f["summary"]["joint"]["Fold96"]=True
        archive(self.folder,223,f)
        with self.assertRaises(ValueError):
            g.front_panel(self.src())

    def test_late(self):
        for passed in (True,False):
            archive(self.folder,224,last(passed))
            html=g.last_panel(self.src())
            self.assertEqual("Last4 passed" in html,passed)
            self.assertEqual("long gaps on start 1462" in html,not passed)
            self.assertIn("87 / 87 of 128 near the start and 90 / 90 here",html)
            self.assertIn("+0.14000 / +0.14000 bits per byte",html)
            self.assertIn("changed it by +0.00100 / +0.00100",html)
        f=last()
        f["text"]["1461"]["Auto"]["remaining"]["bpb"]+=.1
        archive(self.folder,224,f)
        with self.assertRaises(ValueError):
            g.last_panel(self.src())
        f=last()
        f["results"]["1461"]["WideLast4"]["far"]["correct_bits"]+=.1
        archive(self.folder,224,f)
        with self.assertRaises(ValueError):
            g.last_panel(self.src())

    def test_early_and_late_in_summary(self):
        archive(self.folder,219,requests())
        archive(self.folder,224,last(False),False)
        before = g.native_link(self.src())
        self.assertIn('110 / 109 of 128',before)
        self.assertNotIn('90 / 90 of 128',before)
        archive(self.folder,224,last(False))
        self.assertIn('90 / 90 of 128',g.native_link(self.src()))

    def test_lead_compares_medium_and_far_after_both_fits(self):
        archive(self.folder,213,{"rows":{"Bridge":{}}})
        archive(self.folder,214,{"decision":"success"})
        runs={seed:{"Dense":{"result":dict(seconds=12,pairs=83)},
                    "Key":{"result":dict(seconds=9,pairs=13)},
                    "Bridge":{"result":dict(seconds=8,pairs=86+i,far=i)}}
              for i,seed in enumerate(g.SEEDS)}
        intro = g.lead(self.src(),runs,True)
        self.assertIn("86 and 87 of 128",intro)
        self.assertIn("0 and 1 of 128",intro)
        self.assertIn("1.50×",intro)
        runs["1462"]["Bridge"]["result"]["far"] = 0
        self.assertIn("0 of 128 on both starts",g.lead(self.src(),runs,True))
        runs["1462"].pop("Bridge")
        self.assertNotIn('href="#bridge"',g.lead(self.src(),runs,True))

    def test_bridge_link_requires_verified(self):
        old=dict(bpb=.8,seconds=23.1,speed=1.15)
        archive(self.folder,201,dict(rows=dict(Dense=old,Key=old)))
        archive(self.folder,213,dict(rows=dict(Narrow=old,Bridge=old,Local4=old)))
        empty={s:{} for s in g.SEEDS}
        for available in (False,True):
            archive(self.folder,225,reopen(),available)
            html=g.pilot_panel(self.src(),empty)
            self.assertEqual('href="#bridge-request"' in html,available)

    def test_bridge_request(self):
        for failure in (None,"recall","gain","cost"):
            for medium in (False,True):
                archive(self.folder,225,reopen(failure,medium))
                html = g.reopen_panel(self.src())
                self.assertEqual("long-gap test passed on both starts" in html,failure is None)
                self.assertEqual("medium check passed on both starts" in html,not medium)
                self.assertEqual("1.375 / 2.375" in html,failure=="cost")
                self.assertEqual("fell short on spelling cost" in html,failure=="cost")
                self.assertEqual("fell short on the confidence bound" in html,failure=="gain")
                self.assertEqual("fell short on the share of Dense wins" in html,failure=="recall")
                self.assertIn('id="reopen-far"><table',html)
                self.assertIn('id="reopen-medium" hidden',html)
                self.assertIn('exp_00225/001_reopen/verified.json',html)
                self.assertIn('gained 62 / ',html)
                self.assertIn("just before the repeated name",html)
                self.assertEqual("lost 5 / 6" in html,medium)

    def test_bridge_disagreement(self):
        for damage in ("name","scores","stories","cost","decision"):
            data = reopen()
            record = data["results"]["1462"]["Last4"]
            status = data["summary"]["starts"]["1462"]["far"]
            if damage=="name":
                record["medium"]["correct_bits"]+=.01
            elif damage=="scores":
                record["scores"][140][0].reverse()
            elif damage=="stories":
                status["Base"]["shared"]-=1
            elif damage=="cost":
                status["cost"]["Base"]["correct"]["delta_bits"]+=1.
            else:
                data["summary"]["decision"]="negative"
            archive(self.folder,225,data)
            with self.assertRaises(ValueError):
                g.reopen_panel(self.src())

    def test_blend_checks_the_two_goals_separately(self):
        for scenario in ("none","narrow","full","medium","gain","cost","threshold"):
            archive(self.folder,226,blend(scenario))
            html = g.blend_panel(self.src())
            self.assertEqual("Neither start met either target." in html,scenario=="none")
            self.assertEqual("narrower test passed on both starts" in html,scenario in ("full","narrow"))
            self.assertEqual("original F225 test passed on both starts" in html,scenario=="full")
            self.assertIn("half of Last4’s long-gap wins (40 / 40)",html)
            self.assertIn("80% of Dense’s (80 / 80)",html)
            self.assertIn('id="blend-far"><table',html)
            self.assertIn('id="blend-medium" hidden',html)
            self.assertEqual(html.count('class="focus-row"'),2)
            self.assertIn('Swap 10%',html)
            self.assertIn("exp_00226/001_blend/verified.json",html)
            if scenario=="narrow":
                self.assertIn("40 / 41 long pairs",html)
                self.assertIn("85 / 85 medium pairs",html)
                self.assertIn("1.720 / 1.730",html)

    def test_blend_rejects_inconsistent_endpoints_and_verdicts(self):
        archive(self.folder,225,reopen())
        for error in ("shares","changed","bits","endpoint","overall","full"):
            f = blend()
            group = f["results"]["1461"]
            if error=="shares":
                f["shares"]["Mix10"]=.01
            elif error=="changed":
                group["Swap10"]["medium"]["lost"]+=1
            elif error=="bits":
                group["Mix10"]["far"]["correct_delta"]+=1.
            elif error=="endpoint":
                for key in ("correct_bits","correct_delta"):
                    group["Last4"]["far"][key]+=.01
            elif error=="overall":
                f["summary"]["decision"]="negative"
            else:
                f["summary"]["full"]="success"
            archive(self.folder,226,f)
            with self.assertRaises(ValueError):
                g.blend_panel(self.src())

    def test_complete_guide(self):
        for kind in ("pending","negative","inconclusive","success"):
            html=page(kind)
            self.assertEqual(html.count("<section "),5)
            for label in ("folds","spans","allocation","placement","late-requests","bridge-request","bridge-blend","visual-index"):
                self.assertEqual(f'id="{label}"' in html,kind!="pending")
            self.assertEqual('value="219" selected' in html,kind!="pending")
            self.assertEqual('id="native-link"' in html,kind!="pending")
            self.assertEqual('href="#late-requests"' in html,kind!="pending")
            self.assertEqual('value="212" selected' in html,kind=="pending")
            self.assertEqual('Ask4 passed the test' in html,kind=="success")
            self.assertEqual('Last4 passed on both' in html,kind=="success")
            self.assertEqual('Front64 cleared' in html,kind=="success")
            self.assertEqual("long-gap test passed on both starts" in html,kind in ("success","inconclusive"))
            self.assertEqual("medium check passed on both starts" in html,kind in ("success","negative"))
            self.assertEqual('Rise beat both controls' in html,kind=="success")
            self.assertEqual("narrower test passed on both starts" in html,kind in ("success","inconclusive"))
            self.assertEqual("original F225 test passed on both starts" in html,kind=="success")

    def test_media_only_when_present_and_verified(self):
        for d in (True,False):
            path = archive(self.folder,489,visual(d))
            html = g.index_panel(self.src())
            self.assertEqual("passed both" in html,d)
            self.assertIn("Smaller files came from Stream",html)
            self.assertNotIn("forecast.mp4",html)
        for f in ("comparison.html","videos/forecast.mp4"):
            (path/f).parent.mkdir(exist_ok=True,parents=True)
            (path/f).touch()
            self.assertIn(f'exp_00489/out/{f}',g.index_panel(self.src()))
            (path.parent/f).parent.mkdir(exist_ok=True,parents=True)
            (path.parent/f).symlink_to(path/f)
            self.assertIn(f'exp_00489/{f}',g.index_panel(self.src()))
        (path/'verified.json').unlink()
        self.assertEqual(g.index_panel(self.src()),"")

    def test_visual_read_budget_miss(self):
        data = visual()
        data["decision"] = "negative"
        data["results"]["Paired"]["Full"]["touch"]["point"]["mean"] = 28
        data["comparisons"]["Paired"]["reads"]["Full"]["point"]["mean_saved"] = 0
        archive(self.folder,489,data)
        self.assertIn('missed at least one',g.index_panel(self.src()))
        data["decision"] = "success"
        archive(self.folder,489,data)
        with self.assertRaises(ValueError):
            g.index_panel(self.src())


if __name__=="__main__":
    unittest.main()
