import sys, importlib.util, numpy as np, pandas as pd
from pathlib import Path
spec=importlib.util.spec_from_file_location("wc","scripts/08_wind_check.py"); wc=importlib.util.module_from_spec(spec); spec.loader.exec_module(wc)
seasons=[int(s) for s in sys.argv[1:]]
p=wc.load(Path("/home/user/abdata"),seasons)
g=pd.concat([pd.read_parquet(f"/home/user/abdata/interim/games_{s}.parquet")[["game_pk","temperature_2m","venue_name"]] for s in seasons])
hand=p.groupby("pitcher")["p_throws"].first()
c=wc.cells(p).merge(g,on="game_pk"); c["hand"]=c["pitcher"].map(hand)
def show(name,r): print(name, r["n_cells"], {k:(round(v[0],5),round(v[0]/v[1],1)) for k,v in r["coef"].items()})
X=["mod_head","mod_cross","log_density","temperature_2m"]
show("drag +temp",wc.fit(c,"log_drag",X))
show("hb RHP",wc.fit(c[c.hand=="R"],"hb_in",X)); show("hb LHP",wc.fit(c[c.hand=="L"],"hb_in",X))
c["head_out"]=c.mod_head.clip(lower=0); c["head_in"]=c.mod_head.clip(upper=0)
c["cr_pos"]=c.mod_cross.clip(lower=0); c["cr_neg"]=c.mod_cross.clip(upper=0)
show("drag asym",wc.fit(c,"log_drag",["head_out","head_in","mod_cross","log_density","temperature_2m"]))
show("hb asym",wc.fit(c,"hb_in",["cr_pos","cr_neg","mod_head","log_density","temperature_2m"]))
ff=c[c.pitch_type=="FF"]
show("ivb FF RHP+LHP",wc.fit(ff,"ivb_in",X))
print("by park: drag head coef(t), hb cross coef(t)")
for v,d in c.groupby("venue_name"):
    if d.game_pk.nunique()<60: continue
    try:
        a=wc.fit(d,"log_drag",["mod_head","log_density","temperature_2m"])["coef"]["mod_head"]; b=wc.fit(d,"hb_in",["mod_cross","log_density"])["coef"]["mod_cross"]
        print(f"{v[:28]:28s} {a[0]:+.5f} ({a[0]/a[1]:+.1f})  {b[0]:+.4f} ({b[0]/b[1]:+.1f})  sd_head {d.mod_head.std():.1f}")
    except Exception as e: print(v,e)
