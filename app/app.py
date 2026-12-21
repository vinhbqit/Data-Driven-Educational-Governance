"""Pilot self-assessment service (Section 4.5 of the article).

A school completes the questionnaire on LimeSurvey; the end-page script posts the
raw answers to ``/api/v1/classify``. The service codes the answers with the study
codebook, applies the fitted two-stage typology model and returns a link to a
results page. Run with:  DDEG_MODEL=models/typology_model.joblib flask --app app/app.py run
"""
from __future__ import annotations

import os
import uuid

from flask import Flask, abort, jsonify, render_template, request

from ddeg.archetypes import ARCHETYPE_NAMES
from ddeg.codebook import answers_to_indicators, load_codebook
from ddeg.config import GROUPS
from ddeg.model import TypologyModel

MODEL_PATH = os.environ.get("DDEG_MODEL", "models/typology_model.joblib")
ALLOWED_ORIGIN = os.environ.get("DDEG_ALLOWED_ORIGIN", "")   # e.g. https://survey.example.edu.vn
MAX_STORED = int(os.environ.get("DDEG_MAX_RESULTS", "1000"))
REFERENCE = 1   # archetype used as benchmark profile ("comprehensive high performers")

RECOMMENDATIONS_VI = {
    0: ["Tăng cường hỗ trợ học sinh dân tộc thiểu số và học sinh có hoàn cảnh khó khăn (tiếng Việt, học bù, hỗ trợ bán trú).",
        "Bồi dưỡng, nâng chuẩn trình độ đào tạo của giáo viên gắn với phương pháp dạy học và đánh giá theo Chương trình 2018.",
        "Duy trì mức đảm bảo cơ sở vật chất hiện có; ưu tiên nguồn lực mềm hơn là đầu tư thêm thiết bị."],
    1: ["Duy trì mức đầu tư hiện tại và theo dõi các nhóm chỉ số còn thấp hơn mức chuẩn của nhóm.",
        "Đảm nhận vai trò hỗ trợ, chia sẻ kinh nghiệm cho các trường lân cận."],
    2: ["Ưu tiên bổ sung giáo viên các môn chuyên biệt, phòng học và thiết bị dạy học.",
        "Giảm yêu cầu báo cáo hành chính trùng lặp; tập trung hỗ trợ điều kiện thực hiện kế hoạch.",
        "Tổ chức bồi dưỡng chuyên môn gắn với thực hành lớp học."],
}

app = Flask(__name__)
_model = None
_codebook = load_codebook()
_results: dict[str, dict] = {}


def model() -> TypologyModel:
    global _model
    if _model is None:
        _model = TypologyModel.load(MODEL_PATH)
    return _model


@app.after_request
def cors(resp):
    if ALLOWED_ORIGIN:
        resp.headers["Access-Control-Allow-Origin"] = ALLOWED_ORIGIN
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    return resp


@app.get("/health")
def health():
    return {"status": "ok", "model": os.path.basename(MODEL_PATH)}


@app.route("/api/v1/classify", methods=["POST", "OPTIONS"])
def classify():
    if request.method == "OPTIONS":
        return "", 204
    payload = request.get_json(silent=True) or {}
    answers = payload.get("answers", payload)
    if not isinstance(answers, dict) or not answers:
        return jsonify(error="expected a JSON object of LimeSurvey answers"), 400
    X = answers_to_indicators(answers, _codebook)
    missing = int(X.isna().sum(axis=1).iloc[0])
    pred = model().predict(X).iloc[0]
    arche = int(pred["archetype"])
    ref = model().reference_profiles.loc[REFERENCE]
    gaps = sorted(((g.code, g.name, float(pred[g.code]), float(ref[g.code])) for g in GROUPS),
                  key=lambda t: t[2] - t[3])[:5]
    rid = uuid.uuid4().hex
    _results[rid] = {"archetype": arche, "name": ARCHETYPE_NAMES[arche], "missing": missing,
                     "scores": [(g.code, g.name, float(pred[g.code]),
                                 float(model().reference_profiles.loc[arche, g.code])) for g in GROUPS],
                     "gaps": gaps, "recommendations": RECOMMENDATIONS_VI.get(arche, [])}
    while len(_results) > MAX_STORED:
        _results.pop(next(iter(_results)))
    return jsonify(result_id=rid, archetype=arche, archetype_name=ARCHETYPE_NAMES[arche],
                   missing_answers=missing, result_url=request.host_url.rstrip("/") + f"/results/{rid}")


@app.get("/results/<rid>")
def results(rid: str):
    res = _results.get(rid)
    if res is None:
        abort(404)
    return render_template("result.html", r=res)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5050")))
