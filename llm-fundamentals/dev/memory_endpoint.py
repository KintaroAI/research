"""Separate one-hop controls, with independent single-token predictions logged."""
import torch


@torch.no_grad()
def details(m, io, panel, kind, original=False):
    reader = io.reader
    m.eval()
    full = reader.embed(reader.tokens([r[kind] for r in panel.rows])) if original else None
    rows, paired, free = [], 0, 0
    for idx in torch.arange(len(panel),device="cuda").split(64):
        if original:
            qid = panel.obj if kind=="left" else panel.color
            x = io.build(full[idx], None, kind, qid[idx])
            gold = (panel.color_gold if kind=="left" else panel.gold)[idx]
        else:
            x,gold = panel.assemble(m,io,idx,kind)
        choices = (panel.colors if kind=="left" else panel.pair)[idx]
        logits = reader.logits(x)
        answers = logits.gather(1, choices)
        paired += int((answers[choices==gold[:,None]] > answers[choices!=gold[:,None]]).sum())
        free += int((logits.argmax(1)==gold).sum())
        for i, pair, v, top in zip(idx.tolist(), choices.tolist(), answers.tolist(), logits.argmax(1).tolist()):
            r = panel.rows[i]
            query = r["query"] if kind == "left" else r["colors"][r["q"]^r["a"]]
            rows.append(dict(query=query, choices=[reader.tokenizer.decode([p]) for p in pair],
                             scores=v, top=reader.tokenizer.decode([top])))
    return dict(forced=paired, free=free, count=len(rows), positions=x.shape[1]), rows
