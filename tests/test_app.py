import importlib
import os
import sys
from pathlib import Path

import pytest

from ddeg.config import INDICATORS
from ddeg.model import TypologyModel
from ddeg.synthetic import make_synthetic

flask = pytest.importorskip("flask")


def test_classify_endpoint(tmp_path, monkeypatch):
    model, _ = TypologyModel.fit(make_synthetic(n=200, seed=3)[INDICATORS])
    path = tmp_path / "m.joblib"
    model.save(path)
    monkeypatch.setenv("DDEG_MODEL", str(path))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    app_mod = importlib.import_module("app")
    importlib.reload(app_mod)
    client = app_mod.app.test_client()
    assert client.get("/health").status_code == 200
    r = client.post("/api/v1/classify", json={"answers": {"G01Q02": "Đô thị", "G01Q06": "Chuẩn quốc gia mức độ 2"}})
    assert r.status_code == 200
    body = r.get_json()
    assert body["archetype"] in (0, 1, 2)
    assert client.get("/results/" + body["result_id"]).status_code == 200
