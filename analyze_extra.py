import glob, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pat = re.compile(r"([a-z]+)_(local|cluster)_(\d+)r_(\d+)l_s(\d+)\.csv")
rows = []
for f in sorted(glob.glob("results_extra/*.csv")):
    m = pat.match(os.path.basename(f))
    if not m:
        continue
    exp, mode, r, l, s = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
    df = pd.read_csv(f)
    d = df[df["iter"] > 0]                     # skip warm-up iteration
    hit = df[df["return_mean"] >= 475]
    if len(hit):
        i = hit.index[0]
        iters_t, time_t = i + 1, df["iter_s"].iloc[: i + 1].sum()
    else:
        iters_t, time_t = np.nan, np.nan
    rows.append(dict(exp=exp, mode=mode, runners=r, learners=l, seed=s,
                     s_per_iter=d["iter_s"].mean(),
                     sampling_s=d["sampling_s"].mean(),
                     learner_s=d["learner_s"].mean(),
                     iters_to_475=iters_t, time_to_475=time_t))

raw = pd.DataFrame(rows)
raw.to_csv("summary_extra_raw.csv", index=False)
keys = ["exp", "mode", "runners", "learners"]
agg = raw.groupby(keys).agg(["mean", "std"]).drop(columns="seed", level=0)
agg.columns = ["_".join(c) for c in agg.columns]
agg = agg.reset_index().round(2)
agg["n_seeds"] = raw.groupby(keys).size().values
agg.to_csv("summary_extra.csv", index=False)

for exp in ["seeds", "learners"]:
    print(f"\n### {exp}\n")
    print(agg[agg.exp == exp].dropna(axis=1, how="all").to_markdown(index=False))

# plot A: seeds
a = agg[agg.exp == "seeds"]
if len(a):
    labels = [f"{r.mode}\n{r.runners} runners" for r in a.itertuples()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, a["s_per_iter_mean"], yerr=a["s_per_iter_std"], capsize=5)
    ax.set_ylabel("seconds per iteration (mean +/- std over seeds)")
    fig.savefig("seeds_s_per_iter.png", dpi=150, bbox_inches="tight")

# plot B: learners
b = agg[agg.exp == "learners"]
if len(b):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for mode, g in b.groupby("mode"):
        g = g.sort_values("learners")
        ax[0].errorbar(g["learners"], g["s_per_iter_mean"], yerr=g["s_per_iter_std"],
                       marker="o", capsize=4, label=mode)
        ax[1].errorbar(g["learners"], g["learner_s_mean"], yerr=g["learner_s_std"],
                       marker="o", capsize=4, label=mode)
    ax[0].set_title("total seconds per iteration")
    ax[1].set_title("learner update time per iteration")
    for x in ax:
        x.set_xlabel("number of learners"); x.legend(); x.grid(alpha=0.3)
    fig.savefig("learners_scaling.png", dpi=150, bbox_inches="tight")
