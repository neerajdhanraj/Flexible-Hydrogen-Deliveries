from engine import *


def worker(task):
    P, H, n, s, w = task
    fn = p / "raw" / f"{P:g}_{H}_{n}_{s}_{w:g}.npz"
    if d.reuse and fn.exists():
        return
    z = profile(n, s, 1992)
    seconds = time.monotonic()
    vals = []
    for f, S, X in offers:
        out = calc(z, H, f, S, X, P, w)
        vals.append(out)
    np.savez_compressed(fn, out=vals, offer=offers, meta=task)
    print(task, round(time.monotonic() - seconds, 1), flush=True)


if __name__ == "__main__":
    w = float(sys.argv[2])
    limits = list(map(float, sys.argv[3].split(",")))
    todo = [
        (P, H, n, s, w)
        for P in limits
        for H in map(int, sys.argv[4].split(","))
        for n in map(int, sys.argv[5].split(","))
        for s in seeds
    ]
    with Pool(int(sys.argv[1])) as pool:
        pool.map(worker, todo, chunksize=1)
