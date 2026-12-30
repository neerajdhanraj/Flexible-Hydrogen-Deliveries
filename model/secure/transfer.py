from choices import *


def replay(t):
    rule, P, H, n, w, f0, x0, f, S, X = t
    fx = []
    pl = []
    for s in range(501, 506):
        z = profile(n, s, 2018)
        b = P if rule == "guard" else -1.0
        fx.append(calc(z, H, f0, 0, x0, b, w))
        pl.append(calc(z, H, f, S, X, b, w))
    i, j = np.array(fx), np.array(pl)
    ok = max(i[..., 7].max(), j[..., 7].max()) < P + 1.0e-7
    if rule == "guard":
        assert ok
    diff = annual(i, 0, x0, w) - annual(j, S, X, w)
    return dict(
        rule=rule,
        P=P,
        H=H,
        net=n,
        w=w,
        S=S,
        X=X,
        basepeak=i[..., 7].max(),
        peak=j[..., 7].max(),
        both=ok,
        gain=diff.mean() if ok else np.nan,
        better=(diff.mean(1) > 1.0e-6).sum() if ok else np.nan,
    )


if __name__ == "__main__":
    m = pd.read_csv(p.parent / "resample/margins.csv")
    tasks = []
    for r in makechoices().itertuples():
        P, H, n, w = r.P, r.H, r.net, r.w
        tasks.append(("guard", P, H, n, w, r.fixedtheta, r.fixedX, r.plantheta, r.planS, r.planX))
        for j in m[
            (m.net == n)
            & (m.w == w)
            & (m.cap == P)
            & (m.H == H)
            & (m.margin.isin([0, 0.2]))
            & m.base_target.notna()
        ].itertuples():
            tasks.append(
                ("m" + str(j.margin), P, H, n, w, j.base_target, j.base_X, j.theta, j.S, j.X)
            )
    with Pool(int(sys.argv[1])) as pool:
        q = pd.DataFrame(pool.map(replay, tasks))
    q.to_csv(p / "transfer.csv", index=False)
    print(q[q.w == 15].groupby("rule").both.agg(["sum", "size"]))
    print(q[(q.H == 2) & (q.net == 240) & (q.w == 15)].round(3).to_string(index=False))
