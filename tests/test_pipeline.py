import json

import numpy as np
import pytest

from ddeg.codebook import answers_to_indicators, load_codebook
from ddeg.config import GROUPS, INDICATORS
from ddeg.model import TypologyModel
from ddeg.pipeline import run
from ddeg.preprocess import IndicatorScaler
from ddeg.synthetic import make_synthetic


@pytest.fixture(scope="module")
def synth():
    return make_synthetic(n=300, seed=7)


def test_groups_cover_all_indicators():
    cols = [c for g in GROUPS for c in g.columns]
    assert cols == INDICATORS and len(GROUPS) == 31


def test_scaler_range(synth):
    Z = IndicatorScaler().fit_transform(synth)
    assert Z.min().min() >= 0 and Z.max().max() <= 1


def test_model_reproduces_training_assignments(synth):
    model, fit = TypologyModel.fit(synth[INDICATORS])
    pred = model.predict(synth[INDICATORS])
    assert np.array_equal(pred["archetype"].to_numpy(), fit["archetype"])
    assert set(np.unique(fit["archetype"])) == {0, 1, 2}


def test_pipeline_writes_tables(tmp_path, synth):
    f = tmp_path / "x.csv"
    synth.to_csv(f, index=False)
    summary = run(f, tmp_path / "out", model_path=tmp_path / "m.joblib", n_rep=5)
    for name in ["table3_composite_correlations.csv", "table4_stage1_silhouettes.csv",
                 "table5_stability.csv", "table6_archetype_profiles.csv", "summary.json"]:
        assert (tmp_path / "out" / name).exists()
    assert summary["n"] == 300 and "one_per_school" in summary
    json.loads((tmp_path / "out" / "summary.json").read_text())


def test_codebook_coding():
    cb = load_codebook()
    assert len(cb) == 198
    X = answers_to_indicators({"G01Q02": "Đô thị", "G02Q09_SQ002": "30", "G01Q40": "Tham khảo phần lớn theo gợi ý từ các bộ sách giáo khoa."}, cb)
    assert X.loc[0, "I001"] == 4 and X.loc[0, "I008"] == 70 and X.loc[0, "I178"] == 1


def test_reflected_codings():
    from ddeg.codebook import code_value
    assert code_value("2", "reverse_count") == 48.0
    assert code_value("12,5", "reverse_percent") == 87.5
    assert code_value("Đô thị", "area") == 4.0
