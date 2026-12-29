"""F209. Mergeable chronological summaries with a low-rank value response."""
from math import exp, log, sqrt
from time import perf_counter_ns as clock

import numpy as np


B, D, G = 128, 64, 16
ARMS = ('Time16','Time32','Time64','Time128','Moment1','Moment2',
        'Linear','ValueOnly','MassOnly','Reverse','Random','Previous')
RAW = B*2*D*4
COLS = ('seen','old','merges','roots','root_reads','log_roots','slots','corrections',
        'workspace','raw','state','live','peak','fallbacks')
I = {k:j for j,k in enumerate(COLS)}


def layout(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    r = 0 if arm.startswith('Time') else 2 if arm == 'Moment2' else 1
    g = int(arm[4:]) if not r else G
    return g, r, 128+65*r+r*r


class Reader:
    """One stream for a single head. Only completed packets become eligible."""
    def __init__(self, arm, head=0):
        self.arm, self.head = arm, head
        self.g, self.r, self.width = layout(arm)
        self.roots, self.recent = [], []
        self.seen = self.merges = self.root_reads = self.log_roots = self.slots = 0
        self.fallbacks = 0
        self.buf = np.empty((B,2,D))
        self.p = np.empty(B)
        self.q, self.answer, self.temp = (np.empty(D) for _ in range(3))
        self.workspace = sum(x.nbytes for x in (self.buf,self.p,self.q,self.answer,self.temp))
        if self.r:
            self.U = np.empty((self.r,D))
            self.z = np.empty((B,self.r))
            self.coef = np.empty(self.r)
            self.prev = np.zeros(self.r)
            self.square = np.empty((self.r,self.r))
            self.stats = np.empty((4,G))
            self.workspace += sum(x.nbytes for x in (self.U,self.z,self.coef,self.prev,
                                                      self.square,self.stats))
        self.peak = self.workspace

    @property
    def node_bytes(self):
        return self.g*self.width*8

    @property
    def live(self):
        return self.workspace+len(self.roots)*self.node_bytes+len(self.recent)*RAW

    def _normalize(self, u, other=None):
        size = sqrt(float(u@u))
        if size < 1e-9:
            self.fallbacks += 1
            u.fill(0.)
            if other is None:
                u[0] = 1.
            else:
                u[np.abs(other).argmin()] = 1.
                u -= (u@other)*other
                u /= sqrt(float(u@u))
        else:
            u /= size

    def _calibrate(self, queries):
        if self.arm == 'Random':
            np.random.default_rng([209,self.head]).standard_normal(D,out=self.U[0])
            self._normalize(self.U[0])
            return
        if queries is None or queries.shape != (B,D):
            raise ValueError('the first complete packet supplies calibration queries')
        x = self.buf[:,0]
        x[:] = queries
        x.mean(0,out=self.q)
        np.matmul(x,self.q,out=self.p)
        np.matmul(x.T,self.p,out=self.U[0])
        self._normalize(self.U[0])
        if self.r == 2:
            u,v = self.U
            np.multiply(u,x[-1]@u,out=self.q)
            np.subtract(x[-1],self.q,out=self.q)
            np.matmul(x,self.q,out=self.p)
            np.matmul(x.T,self.p,out=v)
            np.multiply(u,v@u,out=self.temp)
            v -= self.temp
            self._normalize(v,u)

    def _fields(self, table):
        # Mean z, uncentered zz and zV. All are formed only when a leaf arrives.
        g,r = self.g,self.r
        return (table[:,128:128+r],table[:,128+r:128+r+r*r].reshape(g,r,r),
                table[:,128+r+r*r:].reshape(g,r,D))

    def _leaf(self):
        table = np.empty((self.g,self.width))
        self.peak = max(self.peak,self.live+table.nbytes)
        kv = self.recent[0]
        if self.g == B:
            table[:] = kv.reshape(B,2*D)
            return table
        self.buf[:] = kv
        width = B//self.g
        self.buf.reshape(self.g,width,128).mean(1,out=table[:,:128])
        if self.r:
            mz,zz,zv = self._fields(table)
            np.matmul(self.buf[:,0],self.U.T,out=self.z)
            z = self.z.reshape(self.g,width,self.r)
            z.mean(1,out=mz)
            np.matmul(z.transpose(0,2,1),z,out=zz)
            zz /= width
            np.matmul(z.transpose(0,2,1),self.buf[:,1].reshape(self.g,width,D),out=zv)
            zv /= width
        return table

    def arrive(self, kv, queries=None):
        if kv.shape != (B,2,D) or kv.dtype != np.float32:
            raise ValueError('expect one float32 packet of complete key-value pairs')
        if not self.seen and self.r:
            self._calibrate(queries)
        elif queries is not None:
            raise ValueError('a later packet cannot recalibrate this index')
        self.seen += 1
        self.recent.append(np.array(kv,copy=True,order='C'))
        self.peak = max(self.peak,self.live)
        if self.seen <= 2:
            return
        blocks, table = 1,self._leaf()
        while self.roots and self.roots[-1][0] == blocks:
            parent = np.empty_like(table)
            # During a carry, the stack still contains the left sibling.
            self.peak = max(self.peak,self.live+table.nbytes+parent.nbytes)
            half = self.g//2
            self.roots[-1][1].reshape(half,2,-1).mean(1,out=parent[:half])
            table.reshape(half,2,-1).mean(1,out=parent[half:])
            self.roots.pop()
            blocks *= 2
            self.merges += 1
            table = parent
            del parent
        self.roots.append((blocks,table))
        self.recent.pop(0)

    def _correct(self, node, a, record):
        mu,zz,zv = self._fields(node)
        mean,x,den,scale = self.stats
        if self.r == 1:
            mean[:] = mu[:,0]
            np.square(mean,out=x)
            np.subtract(zz[:,0,0],x,out=x)
            x *= self.square[0,0]
            source = zv[:,0]
        else:
            np.matmul(mu,a,out=mean)
            np.matmul(zz.reshape(G,-1),self.square.reshape(-1),out=x)
            np.square(mean,out=den)
            x -= den
            # Scores are complete. Reuse the former keys as vector workspace.
            source = self.buf[:G,0]
            np.einsum('gij,i->gj',zv,a,out=source)
        np.maximum(x,0.,out=x)
        if record is not None:
            record[:] = x
        if self.arm != 'Linear':
            np.multiply(x,.5,out=den)
            den += 1.
            if self.arm != 'ValueOnly':
                np.log(den,out=scale)
                self.p[:G] += scale
        if self.arm == 'MassOnly':
            return
        if self.arm == 'Linear':
            scale.fill(a[0])
        else:
            np.divide(a[0] if self.r == 1 else 1.,den,out=scale)
        # muV + lambda * (E[zV] - E[z]muV) without a separate covariance table.
        np.multiply(scale,mean,out=x)
        np.subtract(1.,x,out=x)
        self.buf[:G,1] *= x[:,None]
        np.multiply(source,scale[:,None],out=self.buf[:G,0])
        self.buf[:G,1] += self.buf[:G,0]

    def read(self, query, variances=None):
        if not self.seen or query.shape != (D,):
            raise ValueError('need a current query')
        self.q[:] = query
        if self.r:
            np.matmul(self.U,self.q,out=self.coef)
            self.coef /= 8.
            a = self.prev if self.arm == 'Previous' else self.coef
            if self.arm == 'Reverse':
                np.negative(self.coef,out=self.prev)
                a = self.prev
            np.multiply(a[:,None],a[None,:],out=self.square)
        self.answer.fill(0.)
        self.root_reads += len(self.roots)
        mass, high = 0.,-np.inf
        for j in range(len(self.roots)+len(self.recent)):
            root = j < len(self.roots)
            if root:
                blocks,node = self.roots[j]
                n = self.g
                self.buf[:n] = node[:,:128].reshape(n,2,D)
            else:
                n = B
                self.buf[:] = self.recent[j-len(self.roots)]
            self.slots += n
            buf,p = self.buf[:n],self.p[:n]
            np.matmul(buf[:,0],self.q,out=p)
            p /= 8.
            if root:
                count = blocks*B//n
                if count > 1:
                    self.log_roots += 1
                    p += log(count)
                if self.r:
                    self._correct(node,a,None if variances is None else variances[j])
            peak = max(high,float(p.max()))
            scale = exp(high-peak)
            high = peak
            p -= high
            np.exp(p,out=p)
            mass = mass*scale+p.sum()
            self.answer *= scale
            np.matmul(p,buf[:,1],out=self.temp)
            self.answer += self.temp
        if self.arm == 'Previous':
            self.prev[:] = self.coef
        self.answer /= mass
        return self.answer.copy()

    def trace(self):
        return (self.seen,max(0,self.seen-2),self.merges,len(self.roots),self.root_reads,
                self.log_roots,self.slots,self.root_reads*G if self.r else 0,
                self.workspace,RAW*len(self.recent),len(self.roots)*self.node_bytes,
                self.live,self.peak,self.fallbacks)


def replay(z, arm, head=0):
    if z.ndim != 3 or z.shape[1:] != (3,D) or not len(z) or len(z)%B:
        raise ValueError('whole packets required')
    n = len(z)//B
    m = Reader(arm,head)
    y = np.empty((n,D))
    var = np.full((n,n.bit_length(),G),-1.)
    coefficients = np.zeros((n,2))
    events = np.empty((n,len(COLS)),dtype=np.int64)
    ns = np.empty((n,2),dtype=np.int64)
    for j in range(n):
        early = z[:B,0] if j == 0 and m.r and arm != 'Random' else None
        q,kv = z[(j+1)*B-1,0],z[j*B:(j+1)*B,1:]
        begin = clock()
        m.arrive(kv,early)
        midpoint = clock()
        y[j] = m.read(q,var[j])
        ns[j] = midpoint-begin,clock()-midpoint
        events[j] = m.trace()
        if m.r:
            coefficients[j,:m.r] = m.coef
    return dict(out=y,variance=var,coeff=coefficients,events=events,ns=ns)


def count(arm,row):
    g,r,width = layout(arm)
    s = dict(zip(COLS,map(int,row),strict=True))
    n,reads = s['seen'],s['root_reads']
    # Charge the usual normalization even for a zero vector. A degenerate
    # second direction can additionally require one coordinate deflation.
    calibration = (192 if arm == 'Random' else 40960 if r == 1 else
                   74238+447*s['fallbacks'] if r == 2 else 0)
    leaf = 0 if g == 128 else (128+256*r+2*r*r)*128*s['old']
    merges = 2*g*width*s['merges']
    voting = 259*s['slots']+(g+1)*s['log_roots']+67*(2*n-1+reads)+64*n
    project = n*(128*r+r*r+int(arm == 'Reverse'))
    rate = (0 if not r else 403 if r == 2 else
            {'Linear':197,'ValueOnly':200,'MassOnly':7}.get(arm,202))
    correction = rate*s['corrections']
    return dict(calibration=calibration,leaves=leaf,merges=merges,voting=voting,
                projection=project,correction=correction,build=calibration+leaf+merges,
                read=voting+project+correction,total=calibration+leaf+merges+voting+project+correction)
