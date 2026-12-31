"""Make an owner memory from two independent F594 lexical records before any location exists."""
import hashlib
import torch
from torch.nn import functional as F

from memory_boxes import PEOPLE,OBJECTS,question
from memory_cities import entities
from memory_bridge import Interface
from memory_ground import Compact
from memory_reader import END,BATCH
from memory_pool import Vocabulary
from memory_objective_eval import restore
from memory_fetch import digest

LEXICAL="ddfc4d4a5bf9856e0fcd677e386ef765932bc6fc3a9b2a42558bd7939c8a8fd8"


def checksum(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def lexical(reader,texts,model):
    sources=sorted(set(texts))
    ids={s:i for i,s in enumerate(sources)}
    vocab=Vocabulary(reader,sources)
    slots=vocab.select(model,vocab.encode(sources))[0].bfloat16()
    return slots[[ids[t] for t in texts]]


def write(records,reader,data):
    path=data/"exp_00594/001_objective/lexical"
    assert digest(path/"weights.pt")==LEXICAL
    model=restore(path).requires_grad_(False)
    return tuple(lexical(reader,[r[k] for r in records],model) for k in ("left","right"))


class Join:
    def __init__(self,reader):
        self.io=Interface(reader)
        self.compact=Compact(self.io)
        self.reader=reader
        self.owner_prefix=self.embed(["Who has the"])
        self.owner_end=self.embed(["? Reply with just the person's name."+END])
        suffix=self.owner_query(self.embed([" "+o for o in OBJECTS]))
        assert torch.equal(suffix,self.embed([question(o,False)+END for o in OBJECTS]))

    def owner_query(self,words):
        return torch.cat((self.owner_prefix.expand(len(words),-1,-1),words,
                          self.owner_end.expand(len(words),-1,-1)),1)

    def embed(self,s):
        return self.reader.embed(self.reader.tokens(s))

    def render(self,slots,style):
        """Slots are owner then object for every clause. Names start a new line."""
        mid=self.embed([" has the" if style=="english" else ":"])
        end=self.embed([".\n"])
        words=slots.flatten(0,1)
        pairs=torch.cat((words[:,:1],mid.expand(len(words),-1,-1),
                         words[:,1:],end.expand(len(words),-1,-1)),1)
        return pairs.reshape(len(slots),-1,slots.shape[-1])

    def owner_prompts(self,a,b):
        n=len(a)
        prefix=torch.cat([self.io.begin.expand(n,-1,-1),
                          self.compact.render(a),self.compact.render(b)],1)
        visits=a[:,1::2].reshape(n*2,1,-1)
        return torch.cat((prefix.repeat_interleave(2,0),self.owner_query(visits)),1)

    def conclude(self,a,b):
        """No access to the case metadata, location record, answer options or eventual question."""
        prefix=self.owner_prompts(a,b)
        continuous,discrete,indices,probs=[],[],[],[]
        matrix=self.reader.embed.weight.float()
        for x in prefix.split(BATCH):
            logits=self.reader.logits(x)
            assert logits.shape[-1]==len(matrix)
            p=logits.softmax(-1)
            top=p.argmax(-1)
            soft=(p@matrix).bfloat16()
            assert torch.isfinite(soft).all()
            continuous.append(soft)
            discrete.append(self.reader.embed(top))
            indices.append(top)
            probs.append(p)
        items=a[:,1::2]
        def pairs(ys):
            return torch.stack((torch.cat(ys).reshape_as(items),items),2)
        return (pairs(continuous),pairs(discrete),torch.cat(indices),
                torch.cat(probs),prefix.shape[1])

    def controls(self,records,a,b):
        # The two supplied rules may translate the 16 known owner tokens between
        # leading-space and initial forms. Neither sees which people are present.
        values=self.embed([" "+s for s in PEOPLE]).squeeze(1)
        names=self.embed(PEOPLE).squeeze(1)
        similarity=lambda x,y:F.normalize(x.float(),dim=-1)@F.normalize(y.float(),dim=-1).transpose(-1,-2)
        owners=names[similarity(b[:,1::2],values).argmax(-1)]
        match=similarity(a[:,::2],b[:,::2]).argmax(-1)
        aligned=owners[torch.arange(len(owners),device=a.device)[:,None],match]
        position=torch.stack((owners,a[:,1::2]),2)
        cosine=torch.stack((aligned,a[:,1::2]),2)
        truth=[[name," "+obj] for r in records for obj,name in entities(r)]
        oracle=self.embed([v for pair in truth for v in pair]).view_as(cosine)
        return dict(oracle=oracle,cosine=cosine,position=position),match

    def sweep(self,records,a,b):
        soft,hard,top,p,length=self.conclude(a,b)
        # Only inspect true answers after inference.
        gold=[name for r in records for _,name in entities(r)]
        foil=[name for r in records for _,name in reversed(list(entities(r)))]
        pos=torch.arange(len(gold),device=p.device)
        x=p[pos,[self.reader.ids[n] for n in gold]]
        y=p[pos,[self.reader.ids[n] for n in foil]]
        ids=top.tolist()
        answers=[self.reader.tokenizer.decode([i]) for i in ids]
        good=x>y
        hit=torch.tensor([v==n for v,n in zip(answers,gold)])
        info=dict(accuracy=good.float().mean().item(),probability=x.mean().item(),
                  both=int(good.view(-1,2).all(1).sum()),n=len(gold),positions=length,
                  unrestricted=int(hit.sum()),both_free=int(hit.view(-1,2).all(1).sum()),
                  bytes_per_record=soft[0].numel()*soft.element_size(),
                  soft_hash=checksum(soft),hard_hash=checksum(hard))
        details=[dict(owner=n,other=f,top=v,token=i,p=a,alt=b)
                 for n,f,v,i,a,b in zip(gold,foil,answers,ids,x.tolist(),y.tolist(),strict=True)]
        return dict(soft=soft,hard=hard),details,info
