"""Conversion of questionnaire answers into the 198 coded indicators.

``data/codebook.csv`` lists, for every indicator, its LimeSurvey question code,
attribute group, item wording and coding rule. The same rules are used for the
reference sample and for schools scored by the pilot service.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import INDICATORS

CODEBOOK_PATH = Path(__file__).resolve().parents[2] / "data" / "codebook.csv"

# Indicators whose high values are unfavourable are reflected, c - x, as in the
# original cleaned data set (percentages about 100, head counts about 50). The
# constant has no effect after min-max rescaling, which maps c - x to 1 - x'.
REFLECT_CONSTANTS = {"reverse_percent": 100.0, "reverse_count": 50.0}

CATEGORY_MAPS = {
    "area": {"Biên giới - Hải đảo": 1, "Miền núi, vùng sâu": 2, "Đồng bằng": 3, "Đô thị": 4},
    "regional_policy": {"135": 1, "Biên giới": 2, "Hải đảo": 3, "Không": 4},
    "national_standard": {"Chưa đạt": 1, "Chuẩn quốc gia mức độ 1": 2, "Chuẩn quốc gia mức độ 2": 3},
    "accreditation": {"Chưa kiểm định": 1, "Chưa điểm định": 1,
                      "Cấp độ 1: Trường được đánh giá đạt Mức 1": 2,
                      "Cấp độ 2: Trường được đánh giá đạt Mức 2": 3,
                      "Cấp độ 3: Trường được đánh giá đạt Mức 3": 4,
                      "Cấp độ 4: Trường được đánh giá đạt Mức 4": 5},
    "yes_no": {"Có": 1, "Không": 0, "Y": 1, "N": 0},
    "subject_plan": {"Tham khảo phần lớn theo gợi ý từ các bộ sách giáo khoa.": 1,
                     "Tự xây dựng bám sát chương trình môn học 2018 và phù hợp với điều kiện nhà trường và đối tượng HS": 2},
}


def load_codebook(path: str | Path = CODEBOOK_PATH) -> pd.DataFrame:
    cb = pd.read_csv(path)
    if list(cb["indicator"]) != INDICATORS:
        raise ValueError("codebook.csv must list I001..I198 in order")
    return cb


def _to_float(v) -> float:
    if v is None:
        return np.nan
    if isinstance(v, str):
        v = v.strip().replace(",", ".")
        if v == "":
            return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def code_value(value, rule: str) -> float:
    if rule == "numeric":
        return _to_float(value)
    if rule in REFLECT_CONSTANTS:
        x = _to_float(value)
        return np.nan if np.isnan(x) else REFLECT_CONSTANTS[rule] - x
    mapping = CATEGORY_MAPS[rule]
    key = "" if value is None else str(value).strip()
    if key in mapping:
        return float(mapping[key])
    return _to_float(value)          # value already supplied as a numeric code


def answers_to_indicators(answers: dict, codebook: pd.DataFrame | None = None) -> pd.DataFrame:
    """Map a dict {LimeSurvey code: answer} to a one-row frame of coded indicators.
    Missing answers become NaN and are later imputed with reference-sample means."""
    cb = load_codebook() if codebook is None else codebook
    row = {r.indicator: code_value(answers.get(r.limesurvey_code), r.coding) for r in cb.itertuples()}
    return pd.DataFrame([row], columns=INDICATORS)
