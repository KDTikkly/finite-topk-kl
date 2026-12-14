"""Finite information radius and update certificates. Python 3.10+, standard library.
Head and tail are ordered separately. Natural logarithms. Research examples only.
"""
from math import log,exp,log1p,fsum,floor
from random import Random
from itertools import product

def root_w(a):
    # Solve w exp(w) = a/e
    lo,hi=0.,log1p(a)
    for _ in range(85):
        w=(lo+hi)/2
        if w*exp(w+1)<a: lo=w
        else: hi=w
    return (lo+hi)/2

def radius(M,U):
    """Uniform score cap. Return minimax tail mass, risk, adjacent indices, W(a/e)."""
    if M<1 or not 0<U<1: raise ValueError
    a=U/(1-U)
    w=root_w(a)
    j=min(M-1,floor(M*w/a))
    l=j*a/(M+j*a)
    h=(j+1)*a/(M+(j+1)*a)
    slope=log(a)+log1p(-(h-l)/(1-l))/(h-l)
    s=min(h,max(l,1/(1+exp(-slope))))
    def risk(t):
        return log1p(-t)-log1p(-s)+t*(log(a)+log1p(-s)-log(s))
    return s,max(risk(l),risk(h)),j,j+1,w

def binary(U):
    return log1p(U*exp((1-U)*log1p(-U)/U))

def normalized_radius(M,m,c):
    """Known total tail mass m and individual cap c."""
    if not (0<=m<=M*c and c>0): raise ValueError
    if m==0: return 0.
    k=floor(m/c)
    r=m-k*c
    return k*c*log(M*c/m)+(r*log(M*r/m) if r>0 else 0.)

def certificate(alpha,head_delta,tail_delta,q,caps=None):
    """Minimum improvement for fixed initial probabilities q and logit offsets.
    alpha is the teacher conditional head. caps are raw tail caps / head normalizer.
    Valid for arbitrary positive caps, including unequal caps.
    """
    if caps is None: caps=[min(alpha)]*len(tail_delta)
    assert len(alpha)==len(head_delta) and len(caps)==len(tail_delta)
    d=head_delta+tail_delta
    assert len(d)==len(q) and abs(sum(q)-1)<1e-9 and abs(sum(alpha)-1)<1e-9
    assert min(q)>0 and min(caps)>0
    z=max(d)
    logpart=z+log(fsum(x*exp(y-z) for x,y in zip(q,d)))
    val=fsum(x*y for x,y in zip(alpha,head_delta))
    mass=1.
    for v,b in sorted(zip(tail_delta,caps)):
        if v>=val: break
        val=(mass*val+b*v)/(mass+b)
        mass+=b
    return val-logpart

def kl(p,q):
    return fsum(x*log(x/y) for x,y in zip(p,q) if x)

def brute(M,U):
    # No scalar risk formula. Enumerate full probability vectors and minimize numerically.
    b=U/(M*(1-U))
    head=[1-b,b]
    vertices=[]
    for x in product([0.,b],repeat=M):
        vertices.append([v/(1+sum(x)) for v in head+list(x)])
    def obj(s):
        q=[(1-s)*v for v in head]+[s/M]*M
        return max(kl(p,q) for p in vertices)
    l,h=0.,1.
    for _ in range(90):
        s1=(2*l+h)/3
        s2=(l+2*h)/3
        if obj(s1)<obj(s2): h=s2
        else: l=s1
    return obj((l+h)/2)

if __name__=='__main__':
    print('M U binary exact reserve j j+1 W')
    for M in (10,100000):
        for U in (.10,.50,.81,.91,.98):
            s,r,j,k,w=radius(M,U)
            print(M,U,*['%.9f'%x for x in (binary(U),r,s)],j,k,'%.9f'%w)
    rng=Random(10407)
    err=[]
    for m in range(1,9):
        for b in (.001,.025,.075,.15,.25,.36,.49):
            u=m*b/(1+m*b)
            err.append(abs(radius(m,u)[1]-brute(m,u)))
    print('Vertex enumeration vs theorem',len(err),max(err))
    assert max(err)<1e-10
    errors=[]
    for _ in range(1000):
        m=rng.randint(1,9)
        cap=[.4*rng.random() for _ in range(m)]
        d=[rng.uniform(-3,3) for _ in range(m+2)]
        q=[rng.uniform(.01,1) for _ in d]
        q=[x/sum(q) for x in q]
        qp=[x*exp(y) for x,y in zip(q,d)]
        qp=[x/sum(qp) for x in qp]
        def gain(mask):
            v=[.6,.4]+[x*y for x,y in zip(cap,mask)]
            p=[x/sum(v) for x in v]
            return kl(p,q)-kl(p,qp)
        exact=min(gain(mask) for mask in product([0,1],repeat=m))
        errors.append(abs(exact-certificate([.6,.4],d[:2],d[2:],q,cap)))
    print('Update certificate vs brute force',len(errors),max(errors))
    assert max(errors)<1e-10
