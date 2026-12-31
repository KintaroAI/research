"""F519. Rebuild split membership and recompute every visited score with a separate traversal."""
import numpy as np

eq = np.testing.assert_array_equal
RULES = {'One':['G16'],'Two':['G8','S8'],'Four':['G4','S4','T4','R4']}


def rebuild(k,kind,i):
    # Build membership lists. Full stable sorting substitutes for the partition implementation.
    keys = k.astype(float)
    rows = np.arange(len(k))
    if kind in ('R','S'):
        np.random.default_rng((4825 if kind=='S' else 104825)+i).shuffle(rows)
    levels = []
    parents = [rows]
    for _ in range(int(len(rows)-1).bit_length()):
        groups,children = [],[]
        for members in parents:
            first = len(groups)
            n = len(members)
            if n==1:
                groups.append(members)
            elif kind=='G':
                mat = keys[members]
                a = mat[((mat-mat.mean(0))**2).sum(1).argmax()]
                b = mat[((mat-a)**2).sum(1).argmax()]
                order = np.argsort(mat@(a-b),kind='stable')
                choose = np.zeros(n,bool)
                choose[order[:n//2]] = True
                groups.extend([members[choose],members[~choose]])
            else:
                groups.extend([members[:n//2],members[n//2:]])
            children.append(list(range(first,len(groups))))
        levels.append((groups,children))
        parents = groups
    assert all(len(ids)==1 for ids in parents)
    eq(np.sort(np.concatenate(parents)),np.arange(len(k)))
    count = sum(len(g) for g,_ in levels)
    size = [sum(len(children) for _,children in levels)*16,count*keys.shape[1]*8,8*len(rows),count]
    return keys,levels,size


def audit_path(index,q,width,cap,nodes,values,raw,initial,chosen,storage):
    keys,levels,size = index
    eq(size,storage)
    visited,postponed,terminal = set(),[],[]
    cursor = 0

    def inspect(depth,children):
        nonlocal cursor
        ranked = []
        for j in children:
            group = levels[depth-1][0][j]
            if len(group)==1:
                rep = keys[group[0]]
            else:
                rep = keys[group].sum(0)
                rep /= max(1e-12,np.sqrt(np.sum(rep*rep)))
            score = float(rep@q)
            leaf = int(group[0]) if depth==len(levels) else -1
            assert (depth,j) not in visited and cursor<cap
            visited.add((depth,j))
            d,idx,word = nodes[cursor]
            assert (d,idx,word)==(depth,j,leaf)
            assert abs(score-values[cursor])<2e-11
            if leaf>=0:
                terminal.append((-score,leaf,cursor))
            cursor += 1
            ranked.append((-score,j))
        return ranked

    front = [0]
    for depth,(groups,children) in enumerate(levels,1):
        row = [child for j in front for child in children[j]]
        rank = sorted(inspect(depth,row))
        front = [j for _,j in rank[:width]]
        if depth<len(levels):
            postponed.extend((-depth,z,j) for z,j in rank[width:])
    eq(raw,[groups[j][0] for j in front])
    assert cursor==initial
    while cursor<cap:
        item = min(postponed)
        postponed.remove(item)
        d,_,j = item
        depth = 1-d
        rank = inspect(depth,levels[depth-1][1][j][:cap-cursor])
        if depth<len(levels):
            postponed.extend((-depth,z,key) for z,key in rank)
    assert cursor==len(visited)==len(nodes)==len(values)==cap
    assert min(terminal)[2]==chosen
    return terminal


def audit_routes(a,case,raw,orig):
    k = case+'16384_'
    q,keys = raw[k+'queries'],raw[k+'keys']
    positions,borders = orig[k+'positions'],orig[k+'borders']
    eq(a[case+'_positions'],positions)
    eq(a[case+'_borders'],borders)
    for i,(left,right) in enumerate(zip(borders[:-1],borders[1:],strict=True)):
        trees = {code:rebuild(keys[left:right],code,i) for code in ('G','S','T','R')}
        fresh = keys[left:right].astype('f8')@q[i]
        best = left+fresh.argmax()
        assert positions[best]//8==a[case+'Scan_proposal'][i]//8
        for method,arms in RULES.items():
            chosen = []
            for arm in arms:
                prefix = case+arm+'_'
                fields = [a[prefix+f][i] for f in ('nodes','prices','beam','initial','selection','storage')]
                cap = 280//len(arms)
                terminal = audit_path(trees[arm[0]],q[i],int(arm[1:]),cap,*fields)
                cost,idx,_ = min(terminal)
                assert positions[left+idx]==a[prefix+'proposal'][i] and a[prefix+'cost'][i]==cap
                chosen.append((cost,idx))
            winner = chosen.index(min(chosen))
            assert winner==a[case+method+'_selection'][i]
            assert a[case+method+'_cost'][i]==280
            assert positions[left+chosen[winner][1]]==a[case+method+'_proposal'][i]
