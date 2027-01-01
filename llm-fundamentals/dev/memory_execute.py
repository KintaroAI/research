"""Execute a typed request only after it is chosen. No knowledge of the right path."""
from memory_policy import Browsing, Request


def execute(store,activity,item,at,program,*,hide_second=False):
    if program is None:
        return dict(status="tie",answer=None,proof=[],steps=[],visits=0)
    time, field = program.split("-")
    if time not in ("initial","middle","current") or field not in ("name","city"):
        raise ValueError("invalid program")
    x = Browsing(store,Request(activity,item,"",at),hide_second=hide_second)

    def finish(status, answer=None):
        return dict(status=status,answer=answer,proof=[i for h in x.hits for i in h.stamps],
                    steps=[[list(h.key[1:]),h.status] for h in x.hits], visits=sum(h.visits for h in x.hits))

    if x.hits[0].status!="ok":
        return finish(x.hits[0].status+"-contains")
    x.take("transfer 2" if time=="current" else "transfer 1")
    lookup=x.hits[-1]
    if lookup.status!="ok":
        return finish(lookup.status+"-transfer")
    name = lookup.value[int(time!="initial")]
    if not name:
        return finish("unreadable-role")
    if time=="middle":
        x.take("transfer 2")
        check=x.hits[-1]
        if check.status!="ok":
            return finish(check.status+"-transfer")
        if not check.value[0] or name!=check.value[0]:
            return finish("disagreement")
    if field=="city":
        # A middle owner needs a fourth read. Do not relax the F604 menu.
        visit=store.read([activity,"visit",name],at)
        x.hits.append(visit)
        if visit.status!="ok":
            return finish(visit.status+"-visit")
        return finish("ok",visit.value[0])
    return finish("ok",name)
