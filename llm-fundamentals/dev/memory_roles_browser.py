"""Generate the offline study landing page and final before/after probe."""
from pathlib import Path
import json
import sys


def build(data,page):
    root = data/"exp_00602/001_transfer-roles"
    payload = {key:json.loads((root/(key+".json")).read_text()) for key in ("known","new","results")}
    template = Path(__file__).with_suffix(".html").read_text()
    css = Path(__file__).with_name("memory_width_browser.html").read_text().split("<style>")[1].split("</style>")[0]
    body = template.replace("__STYLES__",css).replace("__ROLES__",json.dumps(payload,separators=(",",":")).replace("<",r"\u003c"))
    page.mkdir(parents=True,exist_ok=True)
    path = page/"study.html"
    path.write_text(body)
    print(path,path.stat().st_size,"bytes")


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
