import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "lines.linewidth": 1.6, "pdf.fonttype": 42})
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
x = [2, 6, 10, 14, 18, 22, 26, 30]  # bucket centers (K tokens)
xl = "Generated position (K tokens)"

# Fig 1: decomposition
tau = [3.50,3.53,3.54,3.42,3.42,3.27,3.15,3.05]
spec = [107.6,106.2,103.5,97.1,94.5,87.7,82.4,77.6]
base = [43.3,42.0,40.5,39.1,37.8,36.7,35.5,34.5]
tr = [1000*t/s for t,s in zip(tau,spec)]; tb = [1000/b for b in base]
eta = [b/r for b,r in zip(tb,tr)]; S = [s/b for s,b in zip(spec,base)]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
ax[0].plot(x, tr, "-o", color=BLUE, ms=4, label="Speculative round")
ax[0].plot(x, tb, "--s", color=ORANGE, ms=4, label="Target-only step")
ax[0].set_ylabel("Time (ms)"); ax[0].set_xlabel(xl); ax[0].set_ylim(0, 45); ax[0].legend(frameon=False, loc="lower right")
ax[0].set_title("(a) Time per round / step", loc="left")
for v, lab, c, ls, mk in ((tau, r"Acceptance length $\tau$", BLUE, "-", "o"), (eta, r"Efficiency $\eta$", AQUA, ":", "^"),
                          (S, "Speedup $S$", ORANGE, "--", "s")):
    ax[1].plot(x, [a/v[0] for a in v], ls, marker=mk, color=c, ms=4, label=lab)
ax[1].axhline(1, color="#999999", lw=0.8)
ax[1].set_ylim(0.8, 1.1); ax[1].set_ylabel("Relative to 0–4K"); ax[1].set_xlabel(xl)
ax[1].legend(frameon=False, loc="lower left"); ax[1].set_title("(b) Indexed to the first bucket", loc="left")
fig.tight_layout(); fig.savefig("figs/decomposition.pdf"); fig.savefig("figs/decomposition.png", dpi=300)

# Fig 2: pooled vs fixed cohorts (problem-weighted)
pooled = [3.50,3.55,3.56,3.43,3.44,3.34,3.19,3.30]; npool = [30,30,24,19,16,12,11,7]
c20 = [3.38,3.45,3.45,3.38,3.43,3.34]          # 12 problems past 20,480 tokens; complete through 20-24K
c28 = [3.38,3.42,3.42,3.40,3.38,3.25,3.24,3.30] # 7 problems reaching the 28-32K bucket
fig, ax = plt.subplots(figsize=(3.3, 2.4))
ax.plot(x, pooled, "-o", color=BLUE, ms=4, label="All problems")
ax.plot(x[:6], c20, "--s", color=ORANGE, ms=4, label="Cohort: 12 problems past 20K")
ax.plot(x, c28, ":^", color=AQUA, ms=4, label="Cohort: 7 problems reaching 28K")
for xi, yi, n in zip(x, pooled, npool):
    if n in (30, 12, 7): ax.annotate(f"n={n}", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.5, color="#555555")
ax.set_ylim(2.8, 3.8); ax.set_ylabel(r"Acceptance length $\tau$"); ax.set_xlabel(xl)
ax.legend(frameon=False, loc="lower left", fontsize=6.5)
fig.tight_layout(); fig.savefig("figs/composition.pdf"); fig.savefig("figs/composition.png", dpi=300)

# Fig 3: repetition across configs
cfg = [("Tengyunw, tree, T=0.6", BLUE, "-", "o", [3.50,3.55,3.56,3.43,3.44,3.34,3.19,3.30], [.029,.049,.063,.063,.066,.093,.062,.050]),
       ("Tengyunw, tree, greedy", ORANGE, "--", "s", [3.50,3.48,3.56,3.47,3.41,3.58,3.84,4.00], [.039,.065,.075,.099,.099,.172,.232,.320]),
       ("AngelSlim, chain-8, T=0.6", AQUA, ":", "^", [2.19,2.24,2.29,2.25,2.26,2.33,2.63,3.16], [.040,.045,.051,.077,.067,.216,.220,.390])]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
for lab, c, ls, mk, al, rp in cfg:
    ax[0].plot(x, rp, ls, marker=mk, color=c, ms=4, label=lab)
    ax[1].plot(x, [a/al[0] for a in al], ls, marker=mk, color=c, ms=4, label=lab)
ax[0].set_ylabel("16-gram repetition rate"); ax[0].set_xlabel(xl); ax[0].set_ylim(0, 0.45)
ax[0].set_title("(a) Repetition", loc="left"); ax[0].legend(frameon=False, loc="upper left")
ax[1].axhline(1, color="#999999", lw=0.8)
ax[1].set_ylabel(r"$\tau$ relative to 0–4K"); ax[1].set_xlabel(xl); ax[1].set_ylim(0.8, 1.5)
ax[1].set_title(r"(b) Acceptance length (problem-weighted)", loc="left")
fig.tight_layout(); fig.savefig("figs/repetition.pdf"); fig.savefig("figs/repetition.png", dpi=300)
print("ok")
