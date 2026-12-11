"""Hierarchical models for whiffs and pitch movement against air density.

Density enters per 10% change: ``d10 = log_density_part / log(1.1)``. Each pitcher-pitch
has its own deviation ``b`` from the league slope on within-park density, partly predicted
by traits. Between-park density has a league slope only; pitcher-specific differences
between parks go to a pitcher-pitch-by-park effect, so they cannot pass as sensitivity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymc as pm

LOG_1P1 = np.log(1.1)
MIN_BREAK_IN = 6.0


@dataclass
class Design:
    """Index arrays and covariates shared by both models."""

    frame: pd.DataFrame
    pitch_types: list[str]
    k: np.ndarray  # pitch type of each cell
    pp: np.ndarray  # pitcher-pitch of each cell
    pps: np.ndarray  # pitcher-pitch-season of each cell
    park: np.ndarray
    km: np.ndarray  # pitch type by month
    pppark: np.ndarray  # pitcher-pitch by park
    controls: np.ndarray  # home, same-handed share (centred), opponent whiff tendency
    control_names: list[str]
    pp_k: np.ndarray  # pitch type of each pitcher-pitch
    z: np.ndarray  # traits of each pitcher-pitch, standardized within pitch type
    trait_names: list[str]
    d_within: np.ndarray
    d_between: np.ndarray
    n_pps: int
    n_park: int
    n_km: int
    n_pppark: int


def make_design(cells: pd.DataFrame, min_cells: int = 8) -> Design:
    """Prepare model inputs from outdoor cells. Drops pitcher-pitches with few games."""
    need = ["d_within", "d_between", "home", "same_hand", "opp_whiff_z"]
    df = cells[~cells["indoor"]].dropna(subset=need).copy()
    df["pp_key"] = df["pitcher"].astype(str) + "_" + df["pitch_type"]
    df = df[df.groupby("pp_key")["game_pk"].transform("nunique") >= min_cells]
    type_cells = df.groupby("pitch_type")["pp_key"].nunique()
    df = df[df["pitch_type"].isin(type_cells[type_cells >= 20].index)].reset_index(drop=True)

    df["pps_key"] = df["pp_key"] + "_" + df["season"].astype(str)
    df["km_key"] = df["pitch_type"] + "_" + df["month"].astype(str)
    pitch_types = sorted(df["pitch_type"].unique())
    k = pd.Categorical(df["pitch_type"], categories=pitch_types).codes
    pp_codes, pp_levels = pd.factorize(df["pp_key"])
    pps_codes, pps_levels = pd.factorize(df["pps_key"])
    park_codes, park_levels = pd.factorize(df["venue_id"])
    km_codes, km_levels = pd.factorize(df["km_key"])
    pppark_codes, pppark_levels = pd.factorize(df["pp_key"] + "_" + df["venue_id"].astype(str))
    controls = np.column_stack([
        df["home"] - 0.5, df["same_hand"] - df["same_hand"].mean(), df["opp_whiff_z"],
    ])

    # Traits: career pitch shape over the window, standardized within pitch type.
    w = df["n"]
    g = df.assign(
        _brk=np.hypot(df["ivb"], df["hb"]) * w, _velo=df["velo"] * w, _spin=df["spin"] * w
    ).groupby("pp_key")[["n", "_brk", "_velo", "_spin"]].sum().loc[pp_levels]
    traits = pd.DataFrame({
        "total_break": g["_brk"] / g["n"], "velo": g["_velo"] / g["n"], "spin": g["_spin"] / g["n"],
    })
    pp_type = pd.Series(pp_levels).str.split("_").str[1].to_numpy()
    traits["pitch_type"] = pp_type
    z = traits.groupby("pitch_type").transform(lambda s: (s - s.mean()) / s.std()).to_numpy()
    pp_k = pd.Categorical(pp_type, categories=pitch_types).codes

    return Design(
        frame=df, pitch_types=pitch_types, k=k, pp=pp_codes, pps=pps_codes, park=park_codes,
        km=km_codes, pppark=pppark_codes, controls=controls,
        control_names=["home", "same_hand", "opp_whiff_z"], n_pppark=len(pppark_levels),
        pp_k=pp_k, z=z, trait_names=["total_break", "velo", "spin"],
        d_within=df["d_within"].to_numpy() / LOG_1P1,
        d_between=df["d_between"].to_numpy() / LOG_1P1,
        n_pps=len(pps_levels), n_park=len(park_levels), n_km=len(km_levels),
    )


def _common_terms(d: Design, rows: np.ndarray, slope_scale: float, beta_scale: float,
                  intercept_scale: float, d_within: np.ndarray | None = None):
    """Linear predictor pieces shared by the two models, for the given rows.

    With a single season every pitcher-pitch has exactly one pitcher-pitch-season, so the
    two baselines are the same effect twice and their scales cannot be told apart. In that
    case the season-level baseline is left out.
    """
    n_k, n_pp = len(d.pitch_types), len(d.pp_k)
    dw = d.d_within if d_within is None else d_within
    seasonal = d.n_pps > n_pp

    sigma_pp = pm.HalfNormal("sigma_pp", intercept_scale)
    sigma_pps = pm.HalfNormal("sigma_pps", intercept_scale) if seasonal else None
    sigma_park = pm.HalfNormal("sigma_park", intercept_scale / 2)
    sigma_km = pm.HalfNormal("sigma_km", intercept_scale / 2)
    a_pp = pm.Normal("a_pp_raw", 0, 1, shape=n_pp) * sigma_pp
    season_term = (
        (pm.Normal("a_pps_raw", 0, 1, shape=d.n_pps) * sigma_pps)[d.pps[rows]] if seasonal else 0.0
    )
    a_park = pm.Normal("a_park_raw", 0, 1, shape=d.n_park) * sigma_park
    a_km = pm.Normal("a_km_raw", 0, 1, shape=d.n_km) * sigma_km
    # Pitcher-pitch by park: absorbs park quirks specific to a pitcher that are not density.
    sigma_pppark = pm.HalfNormal("sigma_pppark", intercept_scale / 2)
    a_pppark = pm.Normal("a_pppark_raw", 0, 1, shape=d.n_pppark) * sigma_pppark
    theta = pm.Normal("theta", 0, intercept_scale, shape=d.controls.shape[1])

    beta_w = pm.Normal("beta_within", 0, beta_scale, shape=n_k)
    beta_b = pm.Normal("beta_between", 0, beta_scale, shape=n_k)
    gamma = pm.Normal("gamma", 0, slope_scale, shape=d.z.shape[1])
    sigma_b = pm.HalfNormal("sigma_b", slope_scale)
    u = pm.Normal("u_raw", 0, 1, shape=n_pp)
    b = pm.Deterministic("b", pm.math.dot(d.z, gamma) + sigma_b * u)

    pp, k = d.pp[rows], d.k[rows]
    return (
        a_pp[pp] + season_term + a_park[d.park[rows]] + a_km[d.km[rows]]
        + a_pppark[d.pppark[rows]] + pm.math.dot(d.controls[rows], theta)
        + dw[rows] * (beta_w[k] + b[pp]) + d.d_between[rows] * beta_b[k]
    )


def whiff_model(d: Design, whiffs: np.ndarray | None = None,
                d_within: np.ndarray | None = None, game_effect: bool = False) -> pm.Model:
    """Binomial model of whiffs per swing. Slopes are on the logit scale per 10% density.

    ``game_effect`` adds a pitcher-game effect shared by all of a pitcher's pitch types in
    one game. Whiff counts vary from game to game by more than a binomial allows, and air
    density is a game-level quantity, so without it the slope intervals are too narrow.
    The frozen model was fit without it; it is used for the robustness refits only.
    """
    df = d.frame
    rows = np.flatnonzero(df["swings"].to_numpy() > 0)
    y = df["whiffs"].to_numpy() if whiffs is None else whiffs
    with pm.Model() as model:
        alpha = pm.Normal("alpha", -1.0, 1.0, shape=len(d.pitch_types))
        eta = alpha[d.k[rows]] + _common_terms(d, rows, 0.3, 0.5, 0.5, d_within)
        if game_effect:
            pg, levels = pd.factorize(df["pitcher"].astype(str) + "_" + df["game_pk"].astype(str))
            sigma_game = pm.HalfNormal("sigma_game", 0.25)
            eta = eta + (pm.Normal("a_game_raw", 0, 1, shape=len(levels)) * sigma_game)[pg[rows]]
        pm.Binomial("y", n=df["swings"].to_numpy()[rows], logit_p=eta, observed=y[rows])
    return model


def movement_rows(d: Design, comp: str = "ivb") -> np.ndarray:
    """Cells whose pitcher-pitch averages at least ``MIN_BREAK_IN`` in this component."""
    df = d.frame
    base = df.groupby("pp_key")[comp].transform("mean")
    ok = (base.abs() >= MIN_BREAK_IN) & (np.sign(df[comp]) == np.sign(base))
    return np.flatnonzero(ok.to_numpy())


def movement_model(d: Design, comp: str = "ivb") -> pm.Model:
    """Model of log break. A slope of ``log(1.1)`` per 10% density is an elasticity of 1,
    so slopes are reported after dividing by ``log(1.1)``.
    """
    df = d.frame
    rows = movement_rows(d, comp)
    y = np.log(df[comp].abs().to_numpy()[rows])
    n = df["n"].to_numpy()[rows]
    pps = d.pps[rows]
    log_spin = np.log(df["spin"].to_numpy()[rows])
    log_velo = np.log(df["velo"].to_numpy()[rows])
    # Centre spin and velocity within pitcher-pitch-season.
    ls = log_spin - pd.Series(log_spin).groupby(pps).transform("mean").to_numpy()
    lv = log_velo - pd.Series(log_velo).groupby(pps).transform("mean").to_numpy()
    with pm.Model() as model:
        alpha = pm.Normal("alpha", 2.5, 1.0, shape=len(d.pitch_types))
        c_spin = pm.Normal("c_spin", 0, 2)
        c_velo = pm.Normal("c_velo", 0, 2)
        eta = (alpha[d.k[rows]] + c_spin * ls + c_velo * lv
               + _common_terms(d, rows, 0.05, 0.2, 0.5))
        s_game = pm.HalfNormal("s_game", 0.1)
        s_pitch = pm.HalfNormal("s_pitch", 0.5)
        sd = pm.math.sqrt(s_game**2 + s_pitch**2 / n)
        pm.StudentT("y", nu=5, mu=eta, sigma=sd, observed=y)
    return model


def diagnostics(idata) -> dict:
    """Divergent transitions and the worst r-hat and effective sample size over all parameters."""
    import arviz as az

    names = [v for v in idata.posterior.data_vars if not v.endswith("_raw")]
    rhat, ess = az.rhat(idata, var_names=names), az.ess(idata, var_names=names)
    return {
        "divergences": int(idata.sample_stats["diverging"].to_numpy().sum()),
        "max_r_hat": float(max(np.nanmax(rhat[v].to_numpy()) for v in names)),
        "min_ess": float(min(np.nanmin(ess[v].to_numpy()) for v in names)),
    }


def fit(model: pm.Model, draws: int = 500, tune: int = 500, chains: int = 4, seed: int = 1):
    """Sample with nutpie."""
    with model:
        return pm.sample(draws=draws, tune=tune, chains=chains, cores=chains,
                         nuts_sampler="nutpie", random_seed=seed, progressbar=False)
