"""Did the oracle and original text get the same choices or only the same accuracy?"""
from hashlib import sha256
import json
from pathlib import Path
import sys


def compare(out):
    data = (out/"test.json").read_bytes()
    stamp = json.loads((out/"audit.json").read_bytes())["files"]["test.json"]
    if sha256(data).hexdigest()!=stamp:
        raise ValueError("test record changed")
    matches = {}
    for cell,entry in json.loads(data)["cells"].items():
        rows = entry["rows"]
        for a,b in (("Actors","Text"),("Direction","Open")):
            n = sum(r["pred"][a]==r["pred"][b] for r in rows)
            if n!=len(rows) or len(rows)!=1024:
                raise ValueError((cell,a,b,n))
            matches[a+"_"+b] = matches.get(a+"_"+b,0)+n
    if set(matches.values())!={4096}:
        raise ValueError("incomplete choices")
    print(matches)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
