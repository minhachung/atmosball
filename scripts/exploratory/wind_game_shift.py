import sys, importlib.util, numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
spec=importlib.util.spec_from_file_location("wc","scripts/08_wind_check.py"); wc=importlib.util.module_from_spec(spec); spec.loader.exec_module(wc)
seasons=[int(s) for s in sys.argv[1:]]
p=wc.load(Path("/home/user/abdata"),seasons)
p["home_pitching"]=(p.inning_topbot=="Top")
# game-level shift: residual of pitch outcome after pitcher-season-pitchtype mean, averaged by game and side
for y in ("hb_in","log_drag","ivb_in"):
    p[y+"_r"]=p[y]-p.groupby(["season","pitcher","pitch_type"])[y].transform("mean")
g=p.groupby(["season","game_pk","venue_id","home_pitching"]).agg(n=("hb_in_r","size"),hb=("hb_in_r","mean"),drag=("log_drag_r","mean"),ivb=("ivb_in_r","mean"),mod_head=("mod_head","first"),mod_cross=("mod_cross","first"),dens=("log_density","first")).reset_index()
w=g.pivot(index=["season","game_pk","venue_id"],columns="home_pitching",values=["hb","drag","ivb"]).dropna()
wx=g.drop_duplicates("game_pk").set_index("game_pk")[["mod_head","mod_cross","dens"]]
w=w.reset_index(); w.columns=["season","game_pk","venue_id","hb_a","hb_h","drag_a","drag_h","ivb_a","ivb_h"]
w=w.join(wx,on="game_pk")
# remove park-season means
for c in ["hb_a","hb_h","drag_a","drag_h","ivb_a","ivb_h","mod_head","mod_cross","dens"]:
    w[c]=w[c]-w.groupby(["season","venue_id"])[c].transform("mean")
print("games",len(w))
for y in ("hb","drag","ivb"):
    r=np.corrcoef(w[y+"_a"],w[y+"_h"])[0,1]
    sd=np.sqrt(max(np.cov(w[y+"_a"],w[y+"_h"])[0,1],0))
    print(y,"home/away game-shift corr",round(r,3),"shared SD",round(sd,4))
m=(w.hb_a+w.hb_h)/2; print("R2 of game hb shift on model cross wind:",round(np.corrcoef(m,w.mod_cross)[0,1]**2,3))
m=(w.drag_a+w.drag_h)/2; X=sm.add_constant(w[["mod_head","dens"]]); print("R2 drag shift on head+density:",round(sm.OLS(m,X).fit().rsquared,3), "density only:",round(np.corrcoef(m,w.dens)[0,1]**2,3))
# whiff first look
sw=p[p.is_swing].copy()
c=sw.groupby(["season","game_pk","venue_id","pitcher","pitch_type"]).agg(n=("is_whiff","size"),whiff=("is_whiff","mean"),mod_head=("mod_head","first"),mod_cross=("mod_cross","first"),log_density=("log_density","first")).reset_index()
c=c[c.n>=5]
mh=p.groupby(["season","pitcher","pitch_type"])["hb_in"].mean().rename("mhb"); c=c.join(mh,on=["season","pitcher","pitch_type"])
c["push_with_break"]=-c.mod_cross*np.sign(c.mhb)   # field-level push is opposite to the 10 m crosswind
c["head_in"]=c.mod_head.clip(upper=0); c["head_out"]=c.mod_head.clip(lower=0)
def show(name,r): print(name, r["n_cells"], {k:(round(v[0],5),round(v[0]/v[1],1)) for k,v in r["coef"].items()})
X=["push_with_break","mod_head","log_density"]
show("whiff all",wc.fit(c,"whiff",X))
for grp,pts in {"FF/SI/CH":["FF","SI","CH"],"breaking":["SL","ST","CU","KC","SV"]}.items():
    show("whiff "+grp,wc.fit(c[c.pitch_type.isin(pts)],"whiff",X))
print("wind SD mph:",c.mod_cross.std(),c.mod_head.std(), "p95 |cross|",c.mod_cross.abs().quantile(.95))
