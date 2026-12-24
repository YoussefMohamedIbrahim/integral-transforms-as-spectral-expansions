"""Numerical checks of the closed-form results in the report.

Usage: python checks.py [name ...]   (needs mpmath; no name runs every check)
The error table in the report and slides comes from the original run, which used
different settings. This script is a separate, higher-precision recheck.
Each check compares a formula with a computation that does not use it.
"""
import sys
import mpmath as mp

mp.mp.dps = 20
pi = mp.pi


def semi_infinite():
    x, err = mp.mpf("0.5"), 0
    for t in (0.05, 0.2, 1, 5):
        num = mp.invertlaplace(lambda s: mp.exp(-x * mp.sqrt(s)) / s, t, method="talbot")
        err = max(err, abs(num - mp.erfc(x / (2 * mp.sqrt(t)))))
    return err


def finite_rod():
    err = 0
    for x in (0.25, 0.5, 0.8):
        for t in (0.05, 0.2, 1):
            U = lambda s: mp.sinh(mp.sqrt(s) * (1 - x)) / (s * mp.sinh(mp.sqrt(s)))
            num = mp.invertlaplace(U, t, method="talbot")
            ser = 1 - x - 2 / pi * mp.fsum(
                mp.sin(n * pi * x) / n * mp.exp(-(n * pi) ** 2 * t) for n in range(1, 40))
            err = max(err, abs(num - ser))
    return err


def gaussian_radial():
    err = 0
    for r in (0, 0.7, 2):
        for t in (0.1, 1):
            num = mp.quad(lambda k: mp.exp(-k * k / 4 - t * k * k) / 2 * mp.besselj(0, k * r) * k,
                          mp.linspace(0, 16, 17))
            err = max(err, abs(num - mp.exp(-mp.mpf(r) ** 2 / (1 + 4 * t)) / (1 + 4 * t)))
    return err


def wedge():
    al, err = pi / 3, 0
    c = pi / (2 * al)
    for r, th in ((0.5, 0.4), (0.8, 0.7), (1.5, 0.4), (3, 0.7)):
        g = lambda w: ((1 / mp.mpf(r)) ** mp.mpc(c, w) / mp.mpc(c, w)
                       * mp.sin(mp.mpc(c, w) * (al - th)) / mp.sin(mp.mpc(c, w) * al)).real
        num = mp.quad(g, mp.linspace(0, 100, 51)) / pi
        q = mp.mpf(r if r < 1 else 1 / mp.mpf(r)) ** (pi / al)
        p = pi * th / al
        S = mp.atan2(q * mp.sin(p), 1 - q * mp.cos(p)) / pi
        err = max(err, abs(num - ((al - th) / al - S if r < 1 else S)))
    return err


def kontorovich_lebedev():
    err = 0
    for tau in (0.5, 1, 2):  # forward transform of rho*exp(-rho)
        num = mp.quad(lambda p: mp.exp(-p) * mp.besselk(1j * tau, p).real, [0, 1e-3, .1, 1, 4, 12, 40])
        err = max(err, abs(num - pi * tau / mp.sinh(pi * tau)))
    for p in (0.5, 2):       # inverse transform of pi*tau/sinh(pi*tau)
        num = 2 / pi * mp.quad(lambda t: t * t * mp.besselk(1j * t, p).real, mp.linspace(0, 36, 19))
        err = max(err, abs(num - p * mp.exp(-p)))
    return err


def conical(tau, eta):
    """P_{-1/2+i tau}(cosh eta), real."""
    return mp.legenp(mp.mpc(-0.5, tau), 0, mp.cosh(eta), type=3).real


def disk():
    err = 0
    for eta, th in ((0.5, 1), (1, 2), (1.5, 0), (0.8, 3), (2, 2.5)):
        D = mp.cosh(eta) - mp.cos(th)
        num = mp.sqrt(2 * D) * mp.quad(
            lambda t: mp.cosh(t * th) / mp.cosh(pi * t) ** 2 * conical(t, eta), mp.linspace(0, 14, 8))
        rho, z = mp.sinh(eta) / D, mp.sin(th) / D
        ex = 2 / pi * mp.asin(2 / (mp.hypot(rho + 1, z) + mp.hypot(rho - 1, z)))
        err = max(err, abs(num - ex))
    return err


def disk_data():
    return max(abs(mp.sqrt(2) * mp.quad(lambda t: conical(t, e) / mp.cosh(pi * t), mp.linspace(0, 16, 9))
                   - 1 / mp.sqrt(1 + mp.cosh(e))) for e in (0.5, 1, 2))


def quoted_facts():
    """The facts F5-F7 that are quoted rather than proved."""
    err = 0
    for nu in (mp.mpc(-0.5, 0.7), mp.mpc(-0.3, 0.4)):
        for x in (mp.mpf(1.5), mp.mpf(3)):
            P = lambda n, y: mp.legenp(n, 0, y, type=3)
            Q = lambda n, y: (mp.sqrt(pi) * mp.gamma(n + 1) / mp.gamma(n + 1.5) / (2 * y) ** (n + 1)
                              * mp.hyp2f1((n + 1) / 2, (n + 2) / 2, n + 1.5, 1 / y ** 2))
            W = P(nu, x) * mp.diff(lambda y: Q(nu, y), x) - mp.diff(lambda y: P(nu, y), x) * Q(nu, x)
            err = max(err, abs(W - 1 / (1 - x * x)),
                      abs(Q(nu, x) - Q(-nu - 1, x) - pi * mp.cot(nu * pi) * P(nu, x)))
    for tau, eta in ((0.7, 1), (2, 1.5)):  # Mehler's integral, t = eta - s^2 removes the endpoint root
        f = lambda s: 2 * s * mp.cos(tau * (eta - s * s)) / mp.sqrt(
            2 * mp.sinh(eta - s * s / 2) * mp.sinh(s * s / 2))
        err = max(err, abs(mp.sqrt(2) / pi * mp.quad(f, [0, mp.sqrt(eta)]) - conical(tau, eta)))
    z, nu = mp.mpc(1.2, 0), mp.mpf("0.3")
    zz = lambda n, y: mp.exp(1j * pi * n) * mp.besselj(n, y)  # J_n(y e^{i pi})
    J, Jm = zz(nu, z), zz(-nu, z)
    H1 = (Jm - mp.exp(-1j * pi * nu) * J) / (1j * mp.sin(nu * pi))
    return max(err, abs(H1 + mp.exp(-1j * pi * nu) * mp.hankel2(nu, z)))


CHECKS = [semi_infinite, finite_rod, gaussian_radial, wedge, kontorovich_lebedev, disk, disk_data, quoted_facts]
if __name__ == "__main__":
    for f in CHECKS:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            print(f"{f.__name__:22s} max abs error {mp.nstr(f(), 2)}", flush=True)
