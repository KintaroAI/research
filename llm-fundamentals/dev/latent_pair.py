"""F194. One replacement adjective in the F193 test, with the same direct gate."""
from pathlib import Path
import sys
import latent_edits as edits

SPEC = edits.audit.HERE.parent/'tasks/00182-latent-pair.json'
FIRST = 'new'

if __name__=='__main__':
    edits.main(sys.argv[1],*map(Path,sys.argv[2:]),first=FIRST,spec_path=SPEC,driver=__file__)
