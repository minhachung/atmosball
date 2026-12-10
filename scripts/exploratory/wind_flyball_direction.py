import glob, io, numpy as np, pandas as pd, statsmodels.api as sm
from atmosball import wind
rows=[]
for s in (2022,2023):
    fs=sorted(glob.glob(f"/home/user/abdata/raw/{s}/*.csv"))
    d=pd.concat([pd.read_csv(f,usecols=["game_pk","launch_speed","launch_angle","hit_distance_sc","hc_x","hc_y"]) for f in fs if open(f).read(20).strip()])
    d=d.dropna(); d=d[(d.launch_speed>=95)&d.launch_angle.between(22,38)]
    g=pd.read_parquet(f"/home/user/abdata/interim/games_{s}.parquet").merge(wind.fetch_azimuths(s),on="venue_id")
    g=g[~g.indoor&g.wind_speed_10m.notna()]
    g["mod_head"],g["mod_cross"]=wind.from_model(g.wind_speed_10m,g.wind_direction_10m,g.azimuth)
    g=pd.concat([g,wind.from_recorded(g.recorded_wind)],axis=1)
    rows.append(d.merge(g[["game_pk","venue_id","mod_head","mod_cross","rec_head","rec_cross","log_density"]],on="game_pk").assign(season=s))
d=pd.concat(rows); print(len(d))
print("corr model vs recorded head/cross:", d.drop_duplicates("game_pk")[["mod_head","rec_head"]].corr().iloc[0,1], d.drop_duplicates("game_pk")[["mod_cross","rec_cross"]].corr().iloc[0,1])
# spray angle: + toward RF
d["pk"]=d.season.astype(str)+"_"+d.venue_id.astype(str)
for src in ("mod","rec"):
    dd=d.dropna(subset=[f"{src}_head"])
    X=pd.concat([dd[[f"{src}_head",f"{src}_cross","log_density","launch_speed","launch_angle"]],pd.get_dummies(dd.pk,dtype=float)],axis=1)
    r=sm.OLS(dd.hit_distance_sc.astype(float),X.astype(float)).fit(cov_type="cluster",cov_kwds={"groups":dd.game_pk.to_numpy()})
    print(src,"distance ft per mph out-to-CF:",round(r.params.iloc[0],3),"t",round(r.tvalues.iloc[0],1),"| per mph cross:",round(r.params.iloc[1],3),"| density",round(r.params.iloc[2],1))
