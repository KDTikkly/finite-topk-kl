"""Exact arithmetic for the threshold example. The proof for all degrees is in FOUR_PAPERS.zh.md."""
from fractions import Fraction as F
from math import erf, exp, pi, sqrt

h = F(1, 2)


def cutoffs(r):
    assert 0 < r < 1
    if r <= h:
        q = r
    elif r <= F(7, 8):
        q = (4*r-h)/3
    else:
        q = 4*r-2-h
    a = min(q, F(1))
    b = q if q <= h else (q+h)/2
    assert (a+b)/2 == r
    return a, b


def risk(coeff, r):
    # Integrate squared loss separately on the retained intervals, monomial basis.
    result = F(0)
    for y, end in enumerate(cutoffs(r)):
        c = list(coeff)
        c[0] -= y
        result += sum(x*z*end**(i+j+1)/(i+j+1)
                      for i,x in enumerate(c) for j,z in enumerate(c))/(2*r)
    return result


def check():
    for k in range(1,100):
        r = F(k,100)
        a,b = cutoffs(r)
        best_constant = b/(2*r)
        assert risk([h],r)-risk([best_constant],r) == (best_constant-h)**2
        assert (best_constant==h) == (r<=h)
        if r <= h:
            assert risk([0,1],r)-F(1,4) == r**2/3-r/2+F(1,4)
    r = F(3,4)
    a,b = cutoffs(r)
    assert (a,b)==(F(5,6),F(2,3))
    gain = risk([h],r)-risk([F(4,9)],r)
    bound = (2*r*gain)**2/(a-b)
    assert gain==F(1,324) and bound==F(1,7776)
    print('99 rational rates checked. Retained-risk improvement',gain,
          'full-risk lower bound',bound)
    for t in (.2,.1,.05,.025):
        f = erf(t/sqrt(2))
        moment = 1-2*t*exp(-t*t/2)/(sqrt(2*pi)*f)
        print('cutoff, retention, moment / retention^2',t,round(f,6),round(moment/f**2,6))
        assert abs(moment/f**2-pi/6) < .01




def design_check():
    # Uniform order-statistic moments, summed two different ways.
    from math import prod
    for n,m in [(20,1),(200,10),(1000,90)]:
        for k in [1,2,4]:
            moment = lambda i: prod(F(i+j,n+1+j) for j in range(2*k))
            assert sum(moment(i) for i in range(1,m+1)) == F(m,2*k+1)*moment(m+1)
    print('9 exact order-statistic moment identities passed')
    for n in (10000,1000000,100000000):
        m = int(sqrt(n))
        print(n,m,round(m*(m+1)*(m+2)/(3*(n+1)*(n+2)),9),round(m/3,3))


if __name__=='__main__':
    check()
    design_check()
