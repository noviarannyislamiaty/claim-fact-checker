import json

from fastapi.testclient import TestClient

from factcheck.api import create_app
from factcheck.cli import main
from factcheck.evaluate import retrieval_recall, run_evaluation
from factcheck.model import OverlapBaseline, metrics
from factcheck.report import to_html, to_json


def test_html_report_colors_and_escaping(checker):
    rep = checker.check_draft("The Veltrix Aero supports <b>spatial</b> audio. Buy it now please.")
    h = to_html(rep)
    assert "<b>spatial</b>" not in h and "&lt;b&gt;" in h
    assert "mark class=\"claim\"" in h and "class=\"skip\"" in h


def test_html_has_labels_not_color_only(checker, data_dir):
    h = to_html(checker.check_draft((data_dir / "drafts" / "product_copy_earbuds.txt").read_text()))
    assert "Refuted" in h and "Supported" in h and "Not enough info" in h and "Suggested correction" in h


def test_json_report_roundtrip(checker):
    rep = checker.check_draft("The Tempo Arc has a 1.4-inch display.")
    assert json.loads(to_json(rep))["summary"]["checked_claims"] == 1


def test_metrics_shape():
    m = metrics(["SUPPORTED", "REFUTED"], ["SUPPORTED", "NOT ENOUGH INFO"])
    assert m["accuracy"] == 0.5 and len(m["confusion_matrix"]) == 3


def test_baseline_never_refutes():
    b = OverlapBaseline().fit([0.1, 0.9, 0.95], ["NOT ENOUGH INFO", "SUPPORTED", "REFUTED"])
    assert "REFUTED" not in b.predict([0.0, 0.5, 1.0])


def test_evaluation_beats_baseline(data_dir, tmp_path):
    r = run_evaluation(data_dir, tmp_path)
    lr, base = r["cv"]["logistic_regression"], r["cv"]["overlap_baseline"]
    assert lr["macro_f1"] > base["macro_f1"] + 0.3
    assert lr["macro_f1"] >= 0.85
    assert len(lr["fold_macro_f1"]) == 5
    assert (tmp_path / "metrics.json").exists()


def test_retrieval_recall_keys(docs, claims):
    r = retrieval_recall(docs, claims)
    assert r["n_claims_with_gold"] == 100
    assert r["hybrid_entity_boost"]["recall@5"] >= r["hybrid_entity_boost"]["recall@1"]


def test_api(checker):
    client = TestClient(create_app(checker=checker))
    assert client.get("/health").json()["documents"] == 50
    r = client.post("/verify", json={"claim": "The Zentor Q9 lasts 12 hours on one charge."})
    assert r.status_code == 200 and r.json()["label"] == "NOT ENOUGH INFO"
    r = client.post("/check", json={"text": "Meet the Veltrix Aero. The Veltrix Aero supports spatial audio."})
    assert r.json()["summary"]["sentences"] == 2
    assert client.post("/check/html", json={"text": "The Tempo Arc has a 1.4-inch display."}).text.startswith("<!DOCTYPE")


def test_api_validation(checker):
    client = TestClient(create_app(checker=checker))
    assert client.post("/verify", json={"claim": "x"}).status_code == 422
    assert client.post("/verify", json={}).status_code == 422
    assert client.post("/verify", json={"claim": "     "}).status_code == 422


def test_cli_verify(data_dir, capsys):
    assert main(["--data", str(data_dir), "verify", "The Lyra Band is sold in 30 countries."]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "NOT ENOUGH INFO"


def test_cli_check_writes_files(data_dir, tmp_path):
    html, js = tmp_path / "a.html", tmp_path / "a.json"
    code = main(["--data", str(data_dir), "check", str(data_dir / "drafts" / "blog_ebike_roundup.txt"),
                 "--html", str(html), "--json", str(js)])
    assert code == 2  # not publish-ready -> non-zero exit for CI gating
    assert html.exists() and json.loads(js.read_text())["summary"]["REFUTED"] >= 1


def test_cli_evaluate_makes_pngs(data_dir, tmp_path):
    assert main(["--data", str(data_dir), "evaluate", "--out", str(tmp_path / "o"), "--docs", str(tmp_path / "d")]) == 0
    assert (tmp_path / "d" / "confusion_matrices.png").stat().st_size > 10000
    assert (tmp_path / "d" / "per_class_f1.png").exists()
