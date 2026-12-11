import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atmosball.models import hierarchical as h

TRUE_SLOPE = 0.8  # logit per 10% of density, far larger than the real effect so a small fit finds it


def _cells(seasons=(2022, 2023), seed=0) -> pd.DataFrame:
    """Simulated cells: 24 pitchers, two pitch types, 12 games per season, known density slope."""
    rng = np.random.default_rng(seed)
    rows, game_pk = [], 0
    for season in seasons:
        for pitcher in range(24):
            velo, spin = 94.0 + pitcher % 5, 2300.0 + 20 * (pitcher % 7)
            for start in range(12):
                game_pk += 1
                venue = pitcher % 6 if start % 2 == 0 else int(rng.integers(0, 6))
                d_within = rng.normal(0, 0.03)
                for pitch_type in ("FF", "SL"):
                    eta = -1.2 + TRUE_SLOPE * d_within / h.LOG_1P1
                    swings = 30
                    rows.append({
                        "pitcher": pitcher, "player_name": f"P{pitcher}", "pitch_type": pitch_type,
                        "game_pk": game_pk, "venue_id": venue, "indoor": False,
                        "season": season, "month": 4 + start // 2,
                        "d_within": d_within, "d_between": (venue - 2.5) * 0.01,
                        "home": float(start % 2 == 0), "same_hand": 0.5, "opp_whiff_z": 0.0,
                        "n": 60, "ivb": 15.0 + rng.normal(), "hb": -6.0, "velo": velo, "spin": spin,
                        "swings": swings,
                        "whiffs": rng.binomial(swings, 1 / (1 + np.exp(-eta))),
                    })
    return pd.DataFrame(rows)


def _fit_script():
    path = Path(__file__).parents[1] / "scripts" / "04_fit_hierarchical.py"
    spec = importlib.util.spec_from_file_location("fit_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_design_indexes_match_the_cells():
    d = h.make_design(_cells())
    assert len(d.frame) == 2 * 24 * 12 * 2
    assert len(d.pp_k) == 48 and d.n_pps == 96
    assert d.pitch_types == ["FF", "SL"]
    assert np.allclose(d.d_within, d.frame["d_within"] / h.LOG_1P1)
    assert d.z.shape == (48, 3) and d.controls.shape == (len(d.frame), 3)


def test_single_season_drops_the_duplicate_baseline():
    one = h.whiff_model(h.make_design(_cells(seasons=(2023,))))
    two = h.whiff_model(h.make_design(_cells()))
    assert "sigma_pps" not in one.named_vars
    assert "sigma_pps" in two.named_vars


def test_game_effect_is_optional():
    d = h.make_design(_cells())
    assert "sigma_game" not in h.whiff_model(d).named_vars
    assert "sigma_game" in h.whiff_model(d, game_effect=True).named_vars


def test_shuffles_keep_each_pitchers_values():
    script = _fit_script()
    d = h.make_design(_cells())
    rng = np.random.default_rng(1)
    for shuffle, min_moved in ((script.shuffle_within, 0.05), (script.shuffle_anomaly, 0.9)):
        dw = shuffle(d, rng)
        frame = d.frame.assign(old=d.d_within, new=dw)
        # Both pitch types of a game keep one shared value.
        assert (frame.groupby(["pitcher", "game_pk"])["new"].nunique() == 1).all()
        # A pitcher's season keeps the same total, so nothing is invented or lost.
        sums = frame.drop_duplicates(["pitcher", "game_pk"]).groupby(["pitcher", "season"])
        assert np.allclose(sums["old"].sum(), sums["new"].sum())
        assert (~np.isclose(frame["old"], frame["new"])).mean() >= min_moved


@pytest.mark.slow
def test_whiff_model_recovers_a_known_slope():
    d = h.make_design(_cells())
    idata = h.fit(h.whiff_model(d), draws=300, tune=300, chains=2)
    beta = idata.posterior["beta_within"].to_numpy().reshape(-1, 2)
    assert np.all(np.abs(beta.mean(0) - TRUE_SLOPE) < 0.3)
    diag = h.diagnostics(idata)
    assert diag["max_r_hat"] < 1.1
    assert diag["divergences"] < 30
