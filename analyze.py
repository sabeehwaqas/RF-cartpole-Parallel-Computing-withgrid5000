import glob, re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
fig, ax = plt.subplots(figsize=(8, 5))
files = sorted(glob.glob("results_*.csv"),
               key=lambda s: (("cluster" in s), int(re.findall(r"(\d+)runners", s)[0])))
for f in files:
    tag = f[len("results_"):-4]
    mode, runners = tag.split("_")
    n = int(runners.replace("runners", ""))
    df = pd.read_csv(f)
    hit = df[df["return_mean"] >= 475]
    t_target = hit["elapsed_s"].iloc[0] if len(hit) else float("nan")
    iters = len(df)
    rows.append({"mode": mode, "nodes": 2 if mode == "cluster" else 1,
                 "runners": n, "iterations": iters,
                 "time_to_475_s": round(t_target, 1),
                 "s_per_iter": round(df["elapsed_s"].iloc[-1] / iters, 2),
                 "env_steps_per_s": round(4000 * iters / df["elapsed_s"].iloc[-1])})
    ax.plot(df["elapsed_s"], df["return_mean"], label=tag)

ax.set_xlabel("elapsed time (s)"); ax.set_ylabel("mean episode return")
ax.set_title("PPO CartPole-v1, RLlib"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("learning_curves.png", dpi=150, bbox_inches="tight")

table = pd.DataFrame(rows)
print(table.to_markdown(index=False))
table.to_csv("summary.csv", index=False)

fig2, ax2 = plt.subplots(figsize=(6, 4))
for mode, g in table.groupby("mode"):
    ax2.plot(g["runners"], g["s_per_iter"], marker="o", label=mode)
ax2.set_xscale("log", base=2); ax2.set_xlabel("env runners")
ax2.set_ylabel("seconds per iteration"); ax2.legend(); ax2.grid(alpha=0.3)
fig2.savefig("time_per_iter.png", dpi=150, bbox_inches="tight")
