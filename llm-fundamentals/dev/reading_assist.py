"""Lazy local inference for the notebook. Never download weights on a memory read."""
from __future__ import annotations

from pathlib import Path
import os


class Assistant:
    def __init__(self,path):
        self.path=Path(path).expanduser()
        self._reader=None

    @property
    def reader(self):
        if self._reader is None:
            if not self.path.is_dir():
                raise ValueError(f"frozen model unavailable at {self.path} (use --model or make fetch)")
            os.environ.setdefault("HF_HUB_OFFLINE","1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS","1")
            os.environ.setdefault("OMP_NUM_THREADS","3")
            os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
            os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
            from memory_reader import Reader
            self._reader=Reader(self.path)
        return self._reader

    @property
    def writer(self):
        from memory_fetch import REV
        from reading_notes import INSTRUCTION,LIMIT,stamp
        return "Qwen2.5-3B-Instruct/"+REV+"/v1/"+stamp(INSTRUCTION)+"/"+str(LIMIT)

    def generate(self,passages,ignore):
        from reading_notes import generate,mask
        both=[(t,mask(t,ignore)) for t in passages]
        texts=list(dict.fromkeys(t for pair in both for t in pair))
        notes,_=generate(self.reader,texts)
        index={t:n["text"] for t,n in zip(texts,notes,strict=True)}
        return [(index[body],index[masked]) for body,masked in both]

    def score(self,contexts,cue,mask_context,mask_cue):
        from reading_likelihood import score
        from reading_notes import encode,mask
        suffix=encode(self.reader,mask(cue,mask_cue))
        examples=[(encode(self.reader,mask(text,mask_context)),suffix) for text in contexts]
        losses,_=score(self.reader,examples)
        return [sum(row)/len(row) for row in losses]

    def choose(self,text,cue,names):
        from reading_cases import prompt
        from reading_gpu import evaluate
        orders=(names,names[::-1])
        logs,_=evaluate(self.reader,[prompt([text],cue,pair) for pair in orders])
        return [dict(zip("AB",pair)).get(log["answer"]) for pair,log in zip(orders,logs,strict=True)]

    def draft(self,content):
        """One optional bounded local generation. Never interpret the reply as a command."""
        import torch
        from memory_reader import START,END
        from reading_notes import config,encode
        ids=encode(self.reader,START+content+END)
        if len(ids)>4096:
            raise ValueError("local draft exceeds 4,096 input tokens, shorten the passage or use a note")
        cfg=config(self.reader)
        cfg.max_new_tokens=96
        with torch.inference_mode():
            x=torch.tensor([ids],device=self.reader.net.device)
            out=self.reader.net.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=cfg)
        suffix=out[0,len(ids):].tolist()
        stops=cfg.eos_token_id if isinstance(cfg.eos_token_id,list) else [cfg.eos_token_id]
        return dict(text=self.reader.tokenizer.decode(suffix,skip_special_tokens=True),
                    input=len(ids),output=len(suffix),ended=bool(suffix and suffix[-1] in stops),
                    revision=self.reader.info["revision"],verified=False)
