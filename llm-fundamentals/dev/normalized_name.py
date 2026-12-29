"""F158. Keep the paired-name protocol, load F156 with its required attention transform."""
from pathlib import Path
import sys
from unittest.mock import patch

import check_story_name as verify
import normalized_stories as training
import story_name as probe
import story_name_page as view
from crossed_graph import digest
from story_normalized import normalized, Reader

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00146-normalized-name.json'
PLAIN_IDS=probe.identities


def identities(folder):
    info=PLAIN_IDS(folder)
    info['code'].update({k:digest(HERE/(k+'.py')) for k in
                         ('normalized_name','story_normalized','normalized_stories','check_story_name')})
    return info


def validate(folder):
    record=probe.read(folder/'verified.json')
    assert record['qualified'] and record['normalization']=='F151'
    assert record['setup_sha']==digest(folder/'setup.json')
    training.qualified(156,folder)
    assert all(record[k]==v for k,v in training.identities(156).items())
    assert verify.Reader is Reader and training.audit.Reader is Reader


def main(cmd,out,folder):
    with normalized(capacity=2048),patch.multiple(probe,SPEC=SPEC,identities=identities), \
         patch.object(verify,'SPEC',SPEC):
        validate(folder)
        if cmd=='setup':
            probe.setup(out,folder)
        elif cmd=='pilot':
            verify.audit(out,folder,True)
        elif cmd=='run':
            data=probe.read(out/'pilot-audit.json')
            assert data['setup']==digest(out/'setup.json') and not data['failed']
            assert data['verifier']==digest(HERE/'check_story_name.py')
            probe.run(out,folder)
        elif cmd=='verify':
            verify.audit(out,folder,False)
        elif cmd=='page':
            with patch.object(view,'PAGE',view.PAGE.replace('F152','F158').replace(
                    'Paired name changes','Paired name changes · Q/K normalization')):
                view.build(out)
        else:
            raise ValueError(cmd)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
