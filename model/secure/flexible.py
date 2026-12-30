"""Allow full regular-gas credit on both networks; reuse identical runs below 3.525 t/h."""

import metrics as met, assess as a, choices as ch, transfer as tr, engine as en
from choices import *
import shutil

dest = p.parent / "fullcredit"
source = p


def full(*args, **kw):
    return en.calc(*args, **kw, user=1.0)


for mod in (met, a, ch, tr):
    mod.p = dest
    mod.calc = full


def worker(t):
    P, H, n, s, w = t
    fn = ch.raw(P, H, n, s, w)
    if d.reuse and fn.exists():
        return
    if P < h + 0.1:
        shutil.copyfile(source / "raw" / fn.name, fn)
        return
    z = profile(n, s, 1992)
    vals = [full(z, H, f, S, X, P, w) for f, S, X in offers]
    np.savez_compressed(fn, out=vals, offer=offers, meta=t)
    print("trained", t, flush=True)


def fin(t):
    P, H, n, w = t
    a.evaltask(t)
    r, _ = met.summary(t)
    obj = tr.replay(
        ("guard", P, H, n, w, r["fixedtheta"], r["fixedX"], r["plantheta"], r["planS"], r["planX"])
    )
    r.update(transfer=obj["gain"], transferpeak=obj["peak"], transferfixed=obj["basepeak"])
    return r


if __name__ == "__main__":
    (dest / "raw").mkdir(exist_ok=True, parents=True)
    (dest / "eval").mkdir(exist_ok=True)
    tasks = a.listings()
    jobs = [(P, H, n, s, w) for P, H, n, w in tasks for s in seeds]
    with Pool(int(sys.argv[1])) as pool:
        pool.map(worker, jobs, chunksize=1)
        df = pd.DataFrame(pool.map(fin, tasks, chunksize=1))
    df.to_csv(dest / "final.csv", index=False)
    print(df[["P", "net", "H", "w", "planS", "gain", "optcost", "transfer"]].round(1))
