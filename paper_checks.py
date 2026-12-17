"""Independent arithmetic checks for retention.tex. Python 3, standard library."""
from fractions import Fraction as F
from math import comb, exp, log, log1p, lgamma, isclose


def endpoints(r):
    # Invert (min(q,1)+inverse_g1(q))/2.
    q = r if r <= F(1, 2) else ((4*r-F(1, 2))/3 if r <= F(7, 8)
                               else 4*r-F(5, 2))
    a, b = min(q, F(1)), min(q, (q+F(1, 2))/2)
    assert a+b == 2*r
    return a, b


def risk(r, c, slope=0):
    a, b = endpoints(r)
    def integral(x, y):
        return (c-y)**2*x + (c-y)*slope*x*x + slope**2*x**3/3
    return (integral(a, 0)+integral(b, 1))/(2*r)


def miss(n, m):
    # P(T <= r-w) by a binomial upper tail, starting at k=m+1.
    p = (m-m**0.5)/n
    k = m+1
    t = exp(lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)
            + k*log(p)+(n-k)*log1p(-p))
    total = t
    while k < n and t > total*1e-16:
        t *= (n-k)/(k+1)*p/(1-p)
        total += t
        k += 1
    return total


if __name__ == "__main__":
    for i in range(1, 1001):
        r = F(i, 1000)
        a, b = endpoints(r)
        assert (a == b) == (i <= 500 or i == 1000)
    assert risk(F(1), 0, 1) == F(1, 3)
    assert risk(F(1, 4), 0, 1) == F(19, 48)
    r = F(3, 4)
    a, b = endpoints(r)
    gap = risk(r, F(1, 2))-risk(r, F(4, 9))
    assert gap == F(1, 324) and (2*r*gap)**2/(a-b) == F(1, 7776)
    assert isclose(miss(8, 4), sum(comb(8, k)*0.25**k*0.75**(8-k) for k in range(5, 9)))
    print("m   n   bump information   P(T <= r-w)")
    for m in (64, 256, 1024, 4096, 16384):
        n = m*m
        w = m**0.5/n
        info = n*w**1.2*2**(-0.2)/1.2
        assert isclose(info, m**0.2*2**(-0.2)/1.2)
        print(m, n, round(info, 4), round(miss(n, m), 5))
