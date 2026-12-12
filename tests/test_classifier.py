"""Model input / output: preprocessing, thresholds, TTA, loading."""

import numpy as np

from smartbin_vision.preprocess import softmax, to_model_input


def test_model_input_shape_and_norm():
    x = to_model_input(np.zeros((100, 80, 3), dtype=np.uint8), 224)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert x.mean() < 0  # black image is below ImageNet mean


def test_softmax_sums_to_one():
    p = softmax(np.array([2.0, 1.0, 0.1]))
    assert abs(p.sum() - 1) < 1e-6 and p.argmax() == 0


def test_live_label_uses_the_same_thresholds_as_the_pipeline():
    from smartbin_vision.classifier import live_label

    text, sure = live_label({"paper": 0.05, "plastic": 0.04, "metal": 0.91}, 0.70)
    assert sure and text.startswith("metal 0.91") and "plastic 0.04" in text
    text, sure = live_label({"paper": 0.75, "plastic": 0.15, "metal": 0.10}, 0.70, {"paper": 0.8})
    assert not sure and text.startswith("uncertain (paper) 0.75")
    _, sure = live_label({"paper": 0.30, "plastic": 0.35, "metal": 0.35}, 0.70)
    assert not sure


def test_try_load_onnx_without_model_returns_none(tmp_path):
    from smartbin_vision.classifier import try_load_onnx

    assert try_load_onnx(tmp_path / "missing.onnx") is None


def test_tta_averages_four_views_in_one_batch():
    from smartbin_vision.classifier import OnnxClassifier

    class FakeSession:
        def __init__(self):
            self.batches = []

        def run(self, _, feeds):
            x = next(iter(feeds.values()))
            self.batches.append(x.shape[0])
            # view i gets logits that favour class i % 3
            return [
                np.array([[5.0 if c == i % 3 else 0.0 for c in range(3)] for i in range(len(x))])
            ]

    clf = OnnxClassifier.__new__(OnnxClassifier)
    clf.classes, clf.input_size, clf._input = ("paper", "plastic", "metal"), 32, "image"
    session = FakeSession()
    clf._session = session  # type: ignore[assignment]
    img = np.zeros((40, 60, 3), np.uint8)
    clf.tta = False
    single = clf.predict(img)
    clf.tta = True
    averaged = clf.predict(img)
    assert session.batches == [1, 4]
    assert max(single, key=lambda k: single[k]) == "paper" and single["paper"] > 0.9
    assert abs(sum(averaged.values()) - 1) < 1e-6
    assert averaged["paper"] > averaged["plastic"]  # views 0 and 3 favour paper
    assert abs(averaged["plastic"] - averaged["metal"]) < 1e-9


def test_model_files_problem_detects_a_stale_onnx(tmp_path):
    import json

    from smartbin_vision.classifier import file_sha256, model_files_problem

    onnx = tmp_path / "classifier.onnx"
    meta = tmp_path / "classifier.json"
    onnx.write_bytes(b"model A")
    assert model_files_problem(onnx) == "classifier.json missing next to classifier.onnx"

    meta.write_text(json.dumps({"classes": ["paper"], "onnx_sha256": file_sha256(onnx)}))
    assert model_files_problem(onnx) is None

    onnx.write_bytes(b"model B")  # an older/newer .onnx copied next to this .json
    problem = model_files_problem(onnx)
    assert problem is not None and "does not match" in problem


def test_model_files_problem_accepts_metadata_without_hash(tmp_path):
    import json

    from smartbin_vision.classifier import model_files_problem

    onnx = tmp_path / "classifier.onnx"
    onnx.write_bytes(b"model exported before the check")
    (tmp_path / "classifier.json").write_text(json.dumps({"classes": ["paper"]}))
    assert model_files_problem(onnx) is None
    assert model_files_problem(tmp_path / "missing.onnx") == "missing.onnx missing"
