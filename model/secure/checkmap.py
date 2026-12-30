from compare import *

g, r = join()
v = pd.read_csv(p.parent / "fullcredit/final.csv")
k = ["P", "H", "net", "w"]
assert np.allclose(g[k], v[k])
assert np.allclose(g[g.P < 4].gain, v[v.P < 4].gain)
assert np.allclose(v.eligible, 266)
z = v[v.w == 15]
m = r[(r.margin == 0) & (r.w == 15) & r.status.isin(["fixed", "gain", "loss"])].merge(
    v[k + ["optcost"]], on=k
)
print("vs original", (m.optcost_y - m.selected_bill).describe())
print("vs limited", (z.optcost - g[g.w == 15].optcost).describe())
print("gains and losses")
for col in ["gain", "transfer"]:
    print((z[col] > 1.0e-5).sum(), (z[col] < -1e-5).sum())
print(z[["P", "H", "net", "planS", "gain", "transfer"]].round(1).to_string(index=False))
print(
    v[(v.net == 240) & (v.H == 2)][
        [
            "P",
            "w",
            "fixedtheta",
            "plantheta",
            "planS",
            "fee",
            "gain",
            "common",
            "baseem",
            "optem",
            "optpeak",
            "transfer",
            "lo",
            "hi",
            "blo",
            "bhi",
            "freq",
            "loss",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
