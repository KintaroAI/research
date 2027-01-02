"""F641. Exhaustive cosine decoding of continuous slots to Qwen input tokens."""
from hashlib import sha256
import math

import torch

from .audit import require


def _unit(x):
    x = x.float()
    length = torch.linalg.vector_norm(x,dim=-1,keepdim=True)
    require((torch.isfinite(length) & (length>1.e-12)).all().item(), "invalid cosine vector")
    return x/length


class Vocabulary:
    """Ascending token IDs and a detached, unit-normalized float32 table."""

    def __init__(self, reader):
        tok, embed = reader.tokenizer, reader.embed
        # Use Qwen's tokenizer.json model.vocab. Added control strings
        # are outside it. Never round-trip individual bytes through text.
        base = tok.backend_tokenizer.get_vocab(with_added_tokens=False)
        model = set(base.values())
        full = set(tok.get_vocab().values())
        special = set(tok.all_special_ids)
        special.update(i for i,t in tok.added_tokens_decoder.items() if t.special)
        special.update((tok.pad_token_id,embed.padding_idx))
        special.discard(None)
        weight = embed.weight
        require(len(model)==len(base) and model and model<=full and
                min(full)>=0 and max(full)<len(weight), "tokenizer and input table disagree")
        ids = torch.tensor(sorted(model-special),device=weight.device,dtype=torch.long)
        self._build(ids,weight,ids)
        self.info.update(
            rule="Base model.vocab IDs excluding all_special_ids, marked specials and padding. "
                 "No added-only or unmapped rows. No text decoding filter.",
            model_tokens=len(model), tokenizer_tokens=len(full), embedding_rows=len(weight),
            added_only=len(full-model), unused_rows=len(weight)-len(full),
            special_ids=sorted(special), excluded_base_ids=sorted(model & special))

    @classmethod
    def from_bank(cls, ids, vectors):
        """Use caller-supplied IDs and matching unnormalized rows, in any order."""
        source = torch.as_tensor(vectors)
        ids = torch.as_tensor(ids,device=source.device)
        require(ids.ndim==1 and ids.dtype in (torch.int8,torch.uint8,torch.int16,
                torch.int32,torch.int64) and source.ndim==2 and len(ids)==len(source),
                "bank row alignment")
        ids, order = torch.sort(ids.long())
        result = cls.__new__(cls)
        result._build(ids,source,order)
        result.info.update(rule="Explicit token bank, sorted by token ID.")
        return result

    @torch.no_grad()
    def _build(self, ids, source, rows):
        require(source.is_floating_point() and source.ndim==2 and source.shape[1]>0
                and len(ids)>=2 and ids[0].item()>=0 and (ids[1:]>ids[:-1]).all().item(),
                "invalid token bank")
        self.ids = ids
        self.table = torch.empty((len(ids),source.shape[1]),device=source.device,dtype=torch.float32)
        # Avoid a second vocabulary-sized copy when converting BF16 embeddings.
        for start in range(0,len(ids),2048):
            section = slice(start,start+2048)
            self.table[section].copy_(_unit(source.index_select(0,rows[section])))
        self.info = dict(size=len(ids),width=source.shape[1],table_bytes=self.table.nbytes,
                         id_bytes=ids.nbytes,ids_sha256=sha256(ids.cpu().numpy().tobytes()).hexdigest())

    def _best(self, slots, atol):
        cosine = _unit(slots) @ self.table.T
        # max(dim) picks the first maximum. The bank is sorted by ID, so
        # this also resolves multi-way ties for the runner-up deterministically.
        first, i = cosine.max(1)
        cosine.scatter_(1,i[:,None],-torch.inf)
        second, j = cosine.max(1)
        # Reuse the score buffer, excluding exactly the winning token.
        cosine.neg_().add_(first[:,None])
        near = (cosine<=atol).sum(1)
        return self.ids[torch.stack((i,j),1)], torch.stack((first,second),1), near

    @torch.no_grad()
    def search(self, slots, *, batch=64, atol=1.e-5):
        """Return (IDs, scores, near) for [*leading, width] slots on the table device.

        The first two tensors have shape [*leading, 2]. Near is an int64
        [*leading] count of other tokens at FP32 cosine gap <= atol.
        """
        require(isinstance(slots,torch.Tensor) and slots.is_floating_point()
                and slots.ndim>=1 and slots.numel()>0 and slots.shape[-1]==self.table.shape[1]
                and slots.device==self.table.device, "invalid slot tensor")
        require(type(batch) is int and batch>0 and math.isfinite(atol) and 0<=atol<=2,
                "invalid search settings")
        shape = slots.shape[:-1]
        flat = slots.reshape(-1,slots.shape[-1])
        # Limit the dense score buffer to 64 MiB for Qwen, regardless of
        # caller batch size. Each chunk still considers every eligible token.
        batch = min(batch,max(1,(64<<20)//(4*len(self.ids))))
        old = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with torch.autocast(device_type=slots.device.type,enabled=False):
                pieces = [self._best(x,atol) for x in flat.split(batch)]
        finally:
            torch.set_float32_matmul_precision(old)
        ids, scores, near = (torch.cat(items) for items in zip(*pieces))
        return ids.reshape(*shape,2), scores.reshape(*shape,2), near.reshape(shape)
