"""Exploratory: pooled per-pitcher spin and velocity slopes on temperature, shrunk toward the mean."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("ps", Path(__file__).parents[1] / "10_grip_pitcher_slopes.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
data_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); seasons = [int(s) for s in sys.argv[3:]]
p = ps.grip.load(data_dir, seasons)
names = p.groupby("pitcher")["player_name"].first()
c = ps.grip.cells(p)
c = c[~c["indoor"] & c["pitch_type"].isin(ps.FASTBALLS)].copy()
tot = c.groupby(["season", "pitcher", "pitch_type"])["n"].sum().reset_index()
top = tot.sort_values("n").groupby(["season", "pitcher"]).tail(1)
c = c.merge(top[["season", "pitcher", "pitch_type"]], on=["season", "pitcher", "pitch_type"])
for y in ("velo", "spin"):
    c[y] = c[y] - c.groupby(["season", "venue_id"])[y].transform("mean")
res = {}
for y in ("spin", "velo"):
    s = pd.concat([ps.slopes(c[c["home"]], y, quad=True, min_games=12),
                   ps.slopes(c[~c["home"]], y, quad=True, min_games=12)])
    s["w"] = 1 / s["se"] ** 2
    g = s.groupby("pitcher").apply(lambda d: pd.Series({
        "b": np.average(d["b"], weights=d["w"]), "se": d["w"].sum() ** -0.5, "blocks": len(d)}))
    mu = np.average(g["b"], weights=1 / g["se"] ** 2)
    tau2 = max(np.average((g["b"] - mu) ** 2 - g["se"] ** 2, weights=1 / g["se"] ** 2), 0)
    g["shrunk"] = mu + (g["b"] - mu) * tau2 / (tau2 + g["se"] ** 2)
    g["post_sd"] = np.sqrt(tau2 * g["se"] ** 2 / (tau2 + g["se"] ** 2))
    print(y, "pitchers", len(g), "mean", round(mu, 2), "between-pitcher SD", round(tau2 ** 0.5, 2))
    res[y] = g.add_prefix(y + "_")
t = pd.concat(res.values(), axis=1); t.insert(0, "name", names.reindex(t.index))
t.sort_values("spin_shrunk").to_csv(out)
pd.set_option("display.width", 200)
cols = ["name", "spin_blocks", "spin_b", "spin_se", "spin_shrunk", "spin_post_sd", "velo_shrunk"]
print(t.sort_values("spin_shrunk")[cols].head(6).round(1)); print(t.sort_values("spin_shrunk")[cols].tail(6).round(1))
print(t[t["name"].fillna("").str.contains("Skubal")][cols + ["velo_b", "velo_se"]].round(2))
