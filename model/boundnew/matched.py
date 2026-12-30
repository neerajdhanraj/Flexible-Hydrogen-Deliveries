from bounded import *
import ctypes as ct

lib = ct.CDLL(str(here / "response.so"))
arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib.shadow.argtypes = [ct.c_int, ct.c_double, ct.c_double, arr, arr, arr, arr]
lib.shadow.restype = ct.c_int


def causal(z, H, S, d):
    sol = np.zeros((z.n, 7))
    err = lib.shadow(z.n, H, S, z.pro, z.fc, d, sol)
    assert err == 0, err
    b, debt, cur, res, act, sq, spill = sol.T
    assert abs(cur.sum()) < 1.0e-6 and abs(b[-1]) < 1.0e-9
    assert (
        max(abs(np.diff(np.r_[0, b]) - (z.pro - h - d[:, 0] + d[:, 3] + cur + res - spill))) < 1e-9
    )
    assert abs(res.sum() - spill.sum() - d[:, 8].sum() + d[:, 4].sum()) < 1e-5
    assert max(abs(debt[8759::8760])) < 1e-7
    assert np.max(abs(np.diff(np.r_[0, b]))) <= 5.6 + 1e-9
    return sol


def projection(z, H, S, d, sol):
    x = z.pro - h - d[:, 0] + d[:, 3]
    t, on, L = reduce(x, H * h, S, d)
    debt = sol[t + L - 1, 1]
    u = np.add.reduceat(sol[:, 2], t)
    e = np.where(on, sol[t, 3], 0)
    a = np.maximum(0, u)
    b = np.where(on, sol[t, 0], 0)
    eps = 1e-7
    assert np.max(np.abs(np.diff(np.r_[0, debt]) - u)) <= eps
    assert np.all(abs(u) <= S * L + eps)
    assert np.all((debt >= -eps) & (debt <= 1.2 + eps))
    assert np.all(abs(debt[(t + L) % 8760 == 0]) <= eps)
    assert (u[on & (t % 8760 == 0)] <= 0.0140625 + eps).all()
    last = np.r_[False, on[:-1]]
    du = np.diff(np.r_[0, u])
    assert ((du[on & last] <= 0.05 + eps) & (du[on & last] >= -0.075 - eps)).all()
    assert np.all((b >= -eps) & (b <= H * h + eps))
    db = np.diff(np.r_[0, b])
    restart = on & ~last & (t > 0)
    assert (np.abs(db[on & ~restart]) <= 5.6 + eps).all()
    assert (db[on] <= x[t[on]] + u[on] + e[on] + restart[on] * H * h + eps).all()
    assert (x[t[on]] + u[on] + e[on] >= -5.6 - eps).all()
    assert a.sum() <= sol[:, 4].sum() + eps
    assert e.sum() <= sol[:, 3].sum() + eps
