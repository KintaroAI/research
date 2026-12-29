"""V488. Count complete flashes separately from lit frames in verified records."""
import json
from pathlib import Path
import sys
import numpy as np
import cursor_flash as f


def inspect(out):
    summary=json.loads((out/'verified.json').read_text())
    result={}
    for case in ('Single','Paired'):
        width=f.WIDTH[case]
        lights=f.lights(288,width)[:,8:64]
        starts=lights & ~np.column_stack((np.zeros(288,bool),lights[:,:-1]))
        assert (starts.sum(1)==8//width).all()
        result[case]={}
        for arm in f.ARMS:
            path=out/case/(arm+'.bin')
            assert f.memory.digest(path)==json.loads(path.with_suffix('.json').read_text())['record_sha256']
            route,stored=f.patch.restore(path,6,288)
            white=f.memory.unpack((stored[..., :4, 8:56]==255).all((-1,-2)),route)
            result[case][arm]={}
            for i,key in enumerate(('aligned','shifted')):
                x=white[:,:,i]
                lit=np.broadcast_to(lights[:,None],x.shape)
                assert f.memory.rows(x[lit])==summary['selection'][case][arm][key]['flash_restored']
                begin=np.broadcast_to(starts[:,None],x.shape)
                hit=x if width==1 else x & np.roll(x,-1,axis=-1)
                result[case][arm][key]=f.memory.rows(hit[begin])
    return result


if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2))
