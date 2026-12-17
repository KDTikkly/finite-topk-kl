"""Independent evaluation of Table 1 via mode-normalized binomial weights."""
from decimal import Decimal as D, localcontext
from math import isqrt

def audit(m, digits):
    with localcontext() as ctx:
        ctx.prec = digits
        n = m*m
        a = m-isqrt(m)
        odds = D(a)/(n-a)
        mode = (n+1)*a//n
        total, tail = D(1), D(0)
        for direction in (-1, 1):
            j, weight = mode, D(1)
            while 0 <= j+direction <= n:
                if direction == 1:
                    weight *= odds*(n-j)/(j+1)
                else:
                    weight *= j/(odds*(n-j+1))
                j += direction
                total += weight
                if j > m:
                    tail += weight
                # Successive ratios decrease away from the mode.
                if n*weight < D(10)**(6-digits):
                    break
        return tail/total

if __name__ == "__main__":
    rows = ["0.12753", "0.14326", "0.15102", "0.15486", "0.15676"]
    for j, expected in enumerate(rows):
        m = 64*4**j
        a, b = audit(m, 35), audit(m, 60)
        print(m, f"{b:.15f}")
        assert abs(a-b) < D("1e-25")
        assert f"{b:.5f}" == expected
