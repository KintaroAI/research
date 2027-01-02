"""F644. Exhaustive float64 decoding to byte-equivalent Qwen input classes."""
from hashlib import sha256
import math

import numpy as np
import torch

from .audit import require

ATOL = 1.e-12  # Diagnostic gap only. Never used for merging rows or ranking.
BATCH = 32
BLOCK = 1024


def _unit(x):
    x = x.double()
    length = torch.linalg.vector_norm(x,dim=-1,keepdim=True)
    require((torch.isfinite(length) & (length>0)).all().item(), "invalid cosine vector")
    return x/length


def _first(source, rows):
    """Return positions in the ID-sorted input. Group raw bytes before any cast."""
    first = np.empty(len(rows),dtype=np.int64)
    seen = {}
    for start in range(0,len(rows),BLOCK):
        block = source.index_select(0,rows[start:start+BLOCK]).contiguous()
        for i,row in enumerate(block.view(torch.uint8).cpu().numpy(),start):
            # Dictionary keys are complete byte strings. A hash collision alone
            # cannot merge two non-identical rows, even for signed zero.
            first[i] = seen.setdefault(row.tobytes(),i)
    return first


def _digest(x):
    return sha256(x.cpu().numpy().tobytes()).hexdigest()


class Vocabulary:
    """F641's ordinary vocabulary, represented by the lowest ID in each exact class.

    canonical[i] gives the representative of ordinary Qwen ID i. For a sparse
    explicit bank, canonical is aligned with the sorted list of supplied IDs.
    ids gives the ID at each row of the normalized float64 search table.
    """
    def __init__(self, reader):
        tok, embed = reader.tokenizer, reader.embed
        base = tok.backend_tokenizer.get_vocab(with_added_tokens=False)
        model, full = set(base.values()), set(tok.get_vocab().values())
        special = set(tok.all_special_ids)
        special.update(k for k,v in tok.added_tokens_decoder.items() if v.special)
        special.update((tok.pad_token_id,embed.padding_idx))
        special.discard(None)
        weight = embed.weight
        require(len(model)==len(base) and model and model<=full
                and min(full)>=0 and max(full)<len(weight), "tokenizer and input table disagree")
        ordinary = sorted(model-special)
        require(ordinary==list(range(len(ordinary))), "noncontiguous ordinary Qwen IDs")
        ids = torch.tensor(ordinary,device=weight.device,dtype=torch.long)
        self._build(ids,weight,ids)
        self.info.update(model_tokens=len(model),tokenizer_tokens=len(full),
                         embedding_rows=len(weight),added_only=len(full-model),
                         unused_rows=len(weight)-len(full),special_ids=sorted(special),
                         excluded_base_ids=sorted(model & special))

    @classmethod
    def from_bank(cls, ids, vectors):
        """Build from an arbitrary token bank, preserving the supplied row dtype."""
        source = torch.as_tensor(vectors)
        ids = torch.as_tensor(ids,device=source.device)
        require(ids.ndim==1 and ids.dtype in (torch.int8,torch.int16,torch.int32,torch.int64,
                torch.uint8) and source.ndim==2 and len(ids)==len(source), "bank row alignment")
        ids, rows = torch.sort(ids.long())
        result = cls.__new__(cls)
        result._build(ids,source,rows)
        return result

    @torch.no_grad()
    def _build(self, ids, source, rows):
        require(source.is_floating_point() and source.ndim==2 and source.shape[1]>0
                and len(ids)>=2 and ids[0].item()>=0 and (ids[1:]>ids[:-1]).all().item(),
                "invalid input bank")
        first = _first(source,rows)
        counts = np.bincount(first,minlength=len(ids))
        keep = torch.as_tensor(np.flatnonzero(counts),device=ids.device)
        require(len(keep)>=2,"need two different input classes")
        self.canonical = ids[torch.as_tensor(first,device=ids.device)]
        self.ids = ids[keep]
        self.table = torch.empty((len(keep),source.shape[1]),device=source.device,dtype=torch.float64)
        chosen = rows[keep]
        for start in range(0,len(keep),BLOCK):
            part = slice(start,start+BLOCK)
            self.table[part].copy_(_unit(source.index_select(0,chosen[part])))
        self.info = dict(ordinary=len(ids),size=len(keep),width=source.shape[1],
                         multiple=int((counts>1).sum()),affected=int(counts[counts>1].sum()),
                         largest=int(counts.max()),source_dtype=str(source.dtype),
                         dtype=str(self.table.dtype),table_bytes=self.table.nbytes,
                         id_bytes=self.ids.nbytes,canonical_bytes=self.canonical.nbytes,
                         ids_sha256=_digest(self.ids),canonical_sha256=_digest(self.canonical),
                         atol=ATOL,batch=BATCH,rule="Exact source bytes, lowest ID per class")

    def _best(self, slots, atol):
        cosine = _unit(slots) @ self.table.T
        # Ascending representatives and first-maximum reductions resolve ties
        # for both choices, without treating a merely close score as a tie.
        first,i = cosine.max(1)
        cosine.scatter_(1,i[:,None],-torch.inf)
        second,j = cosine.max(1)
        cosine.neg_().add_(first[:,None])
        near = (cosine<=atol).sum(1)
        return self.ids[torch.stack((i,j),1)], torch.stack((first,second),1), near

    @torch.no_grad()
    def search(self, slots, *, batch=BATCH, atol=ATOL):
        """Return leading two IDs, float64 scores, and count of other classes within atol.

        IDs and scores append a length-two axis to slots.shape[:-1]. The count
        keeps the leading shape, including every repeated request.
        """
        require(isinstance(slots,torch.Tensor) and slots.is_floating_point()
                and slots.ndim>=1 and slots.numel()>0 and slots.shape[-1]==self.table.shape[1]
                and slots.device==self.table.device, "invalid slot tensor")
        require(type(batch) is int and batch>0 and math.isfinite(atol) and 0<=atol<=2,
                "invalid search settings")
        shape = slots.shape[:-1]
        flat = slots.reshape(-1,slots.shape[-1])
        # Bound the Qwen score matrix at 64 MiB, with no vocabulary pruning.
        batch = min(batch,max(1,(64<<20)//(8*len(self.ids))))
        old = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with torch.autocast(device_type=slots.device.type,enabled=False):
                pieces = [self._best(x,atol) for x in flat.split(batch)]
        finally:
            torch.set_float32_matmul_precision(old)
        ids, scores, near = (torch.cat(items) for items in zip(*pieces))
        return ids.reshape(*shape,2), scores.reshape(*shape,2), near.reshape(shape)
