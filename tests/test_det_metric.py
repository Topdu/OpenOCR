import numpy as np
import pytest

from opendet.metrics import build_metric
from opendet.metrics import eval_det_iou
from opendet.metrics.det_metric import DetFCEMetric


def rectangle(left=0, right=10, bottom=0, top=10):
    return np.array([(left, bottom), (right, bottom), (right, top), (left, top)])


def batch(gt, pred, scores=None):
    if scores is None:
        scores = [0.91] * len(pred)
    return (
        [{"points": pred, "scores": scores}],
        [None, None, [[p for p, _ in gt]], [[i for _, i in gt]]],
    )


@pytest.mark.parametrize("iou,expected", [
    (np.nextafter(0.5, 0.0), 1), (0.5, 0), (np.nextafter(0.5, 1.0), 0),
])
def test_iou_threshold_is_strict(iou, expected):
    m = build_metric({"name": "DetMetric"})
    m.evaluator.iou_constraint = iou
    m(*batch([(rectangle(), False)], [rectangle(right=5)]))
    assert m.results == [{"gtCare": 1, "detCare": 1, "detMatched": expected}]


@pytest.mark.parametrize("area_precision,expected", [
    (np.nextafter(0.5, 0.0), 0), (0.5, 1), (np.nextafter(0.5, 1.0), 1),
])
def test_ignored_overlap_threshold_is_strict(area_precision, expected):
    m = build_metric({"name": "DetMetric"})
    m.evaluator.area_precision_constraint = area_precision
    m(*batch([(rectangle(right=5), True)], [rectangle()]))
    assert m.results == [{"gtCare": 0, "detCare": expected, "detMatched": 0}]


@pytest.mark.parametrize("reverse,expected", [(False, 1), (True, 2)])
def test_matching_order_is_input_order_not_confidence(reverse, expected):
    m = build_metric({"name": "DetMetric"})
    det = [rectangle(1, 13), rectangle()]
    scores = [0.7, 0.95]
    if reverse:
        det.reverse()
        scores.reverse()
    m(*batch([(rectangle(), False), (rectangle(4, 14), False)], det, scores))
    assert m.results == [{"gtCare": 2, "detCare": 2, "detMatched": expected}]
    v = expected / 2
    assert m.get_metric() == {"precision": v, "recall": v, "hmean": v}
    assert m.get_metric() == {"precision": 0, "recall": 0, "hmean": 0}


def test_variable_length_polygons_and_invalid_rings():
    triangle = [(0.0, 0.0), (10.0, 0.0), (3.0, 8.0)]
    concave = [(20.0, 0.0), (30.0, 0.0), (30.0, 10.0), (25.0, 4.0), (20.0, 10.0)]
    bowtie = [(0, 0), (10, 10), (10, 0), (0, 10)]
    collinear = [(40, 0), (46, 0), (48, 0)]
    m = build_metric({"name": "DetMetric"})
    m(*batch(
        [(triangle, False), (bowtie, False), (concave, False), (collinear, True)],
        [bowtie, triangle[::-1], collinear, concave[::-1]],
    ))
    assert m.get_metric() == {"precision": 1, "recall": 1, "hmean": 1}


def test_fce_score_thresholds_are_inclusive_and_ordered():
    m = DetFCEMetric()
    m(*batch([(rectangle(), False)], [rectangle(), rectangle(20, 30)], [0.9, 0.5]))
    result = m.get_metric()
    assert list(result) == ["thr 0.3", "thr 0.4", "thr 0.5", "thr 0.6", "thr 0.7",
                            "thr 0.8", "thr 0.9", "hmean"]
    assert result["thr 0.5"] == "precision:0.50000 recall:1.00000 hmean:0.66667"
    perfect = "precision:1.00000 recall:1.00000 hmean:1.00000"
    assert result["thr 0.6"] == result["thr 0.9"] == perfect
    assert result["hmean"] == 1


def test_constructs_one_polygon_per_input(monkeypatch):
    original = eval_det_iou.Polygon
    calls = []

    def instrument(points):
        calls.append(points)
        return original(points)

    monkeypatch.setattr(eval_det_iou, "Polygon", instrument)
    gt = [(rectangle(), False), (rectangle(20, 30), True)]
    pred = [
        rectangle(), rectangle(20, 30), rectangle(40, 50), [(0, 0), (10, 0), (20, 0)]
    ]
    m = build_metric({"name": "DetMetric"})
    m(*batch(gt, pred))
    assert m.get_metric() == {"precision": 0.5, "recall": 1.0, "hmean": 2.0 / 3.0}
    assert len(calls) == len(gt) + len(pred)
