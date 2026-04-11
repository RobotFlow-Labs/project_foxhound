"""Tests for evaluation harness."""

from anima_foxhound.eval import (
    compute_iou,
    compute_center_distance,
    precision_at_threshold,
    success_at_thresholds,
    evaluate_sequence,
    TrackingResult,
    evaluate_benchmark,
)


def test_iou_perfect_overlap() -> None:
    assert compute_iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0


def test_iou_no_overlap() -> None:
    assert compute_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_iou_partial_overlap() -> None:
    iou = compute_iou([0, 0, 2, 2], [1, 1, 3, 3])
    assert 0.1 < iou < 0.2  # 1/7 ~= 0.143


def test_center_distance_same_box() -> None:
    assert compute_center_distance([0, 0, 2, 2], [0, 0, 2, 2]) == 0.0


def test_center_distance_shifted() -> None:
    dist = compute_center_distance([0, 0, 2, 2], [3, 0, 5, 2])
    assert abs(dist - 3.0) < 1e-5


def test_precision_all_close() -> None:
    distances = [5.0, 10.0, 15.0, 3.0]
    assert precision_at_threshold(distances, threshold=20.0) == 1.0


def test_precision_some_far() -> None:
    distances = [5.0, 25.0, 15.0, 30.0]
    assert precision_at_threshold(distances, threshold=20.0) == 0.5


def test_success_perfect() -> None:
    ious = [1.0, 1.0, 1.0]
    auc = success_at_thresholds(ious)
    assert auc > 0.9


def test_success_zero() -> None:
    ious = [0.0, 0.0, 0.0]
    auc = success_at_thresholds(ious)
    # At threshold=0, all pass; at threshold>0, none pass
    assert 0.0 < auc < 0.1


def test_evaluate_sequence() -> None:
    result = TrackingResult(
        sequence_name="test",
        pred_boxes=[[0, 0, 1, 1], [0.1, 0.1, 1.1, 1.1]],
        gt_boxes=[[0, 0, 1, 1], [0, 0, 1, 1]],
        fps=100.0,
    )
    metrics = evaluate_sequence(result)
    assert "precision" in metrics
    assert "success" in metrics
    assert metrics["success"] > 0


def test_evaluate_benchmark() -> None:
    results = [
        TrackingResult("seq1", [[0, 0, 1, 1]], [[0, 0, 1, 1]], fps=200.0),
        TrackingResult("seq2", [[0, 0, 1, 1]], [[0, 0, 1, 1]], fps=250.0),
    ]
    bench = evaluate_benchmark(results, "UAVDT")
    assert bench.dataset_name == "UAVDT"
    assert bench.precision == 100.0
    assert bench.num_sequences == 2
