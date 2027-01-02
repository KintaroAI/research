"""F629. A question formed from the emitted token. No lookup of the correct owner."""
from memory_reader import START, END

from .audit import require
from .bridge_path import second_turn,FOLLOW


def literal(body,word):
    visits = "\n".join(body.splitlines()[:2])
    question = FOLLOW.replace("that person",word)
    return "<|im_end|>\n"+START+visits+"\n"+question+END,question


class Explicit:
    def __init__(self,reader,first):
        ids = set()
        for split,rows in first.items():
            arms = ["Text","Empty"]+([] if split=="pilot" else ["Soft"])
            ids.update(r["top"][a][0][0] for r in rows for a in arms)
        self.bank = {}
        for i in sorted(ids):
            word = reader.tokenizer.decode([i])
            require(reader.single(word)==i, "unambiguous generated token")
            self.bank[str(i)] = dict(word=word,spaced=reader.single(" "+word))

    def __call__(self,reader,rows,arm):
        turns = []
        for r in rows:
            token = self.bank[str(r["emitted"][arm])]
            word = token["word"]
            turn,question = literal(r["suffix"],word)
            require(turn.replace(question,FOLLOW)==second_turn(r),"literal cue only")
            r.setdefault("cue",{})[arm] = word
            r.setdefault("inserted",{})[arm] = token["spaced"]
            r.setdefault("question",{})[arm] = question
            turns.append(turn)
        expected = reader.tokens(["Which city did"]).shape[1]
        actual = reader.tokens([r["question"][arm] for r in rows])[:,expected].tolist()
        require(actual==[r["inserted"][arm] for r in rows],"spaced token")
        return turns
