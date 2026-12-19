"""Tests for the scores and analyses read from stored predictions, against hand counts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driving_scenes.modeling.evaluate import (
    ap_by_size_at,
    box_fit,
    compare_runs,
    detection_reliability,
    detections_by_size,
    extreme_frames,
    fixed_mask_counts,
    flat_columns,
    frame_scores,
    frame_titles,
    gain_verdicts,
    gradnorm_shares,
    match_detections,
    operating_points,
    recall_by,
    score_predictions,
    scores_at,
    scores_by_group,
    side_by_side,
    size_scores,
    threshold_sweep,
)
from driving_scenes.modeling.predict import Predictions
from tests.conftest import PREDICTED_SIGNS as SIGNS
from tests.conftest import make_predictions


def test_matching_is_greedy_from_the_most_confident_detection():
    truth = np.array([[0.0, 0, 10, 10]])
    boxes = np.array([[1.0, 0, 11, 10], [0.0, 0, 10, 10]])
    # The more confident box takes the sign even though the other one fits it better.
    assert match_detections(boxes, np.array([0.9, 0.5]), truth).tolist() == [True, False]
    assert match_detections(boxes, np.array([0.5, 0.9]), truth).tolist() == [False, True]
    assert match_detections(boxes, np.array([0.9, 0.5]), np.zeros((0, 4))).tolist() == [False] * 2


def test_frame_scores_count_found_missed_and_false_alarms():
    table = frame_scores(make_predictions(), SIGNS, score_threshold=0.5).set_index("frame_id")
    assert table.loc["a", ["signs", "found", "missed", "false_alarms"]].tolist() == [2, 1, 1, 1]
    assert table.loc["a", "sign_f1"] == pytest.approx(2 / (2 + 1 + 1))
    assert table.loc["b", ["found", "false_alarms"]].tolist() == [1, 0]
    assert table.loc["a", "road_iou"] == pytest.approx(6 / 10)
    assert table.loc["c", "road_iou"] == 0.0, "road called where there is none"
    assert np.isnan(table.loc["c", "sign_f1"]), "a frame without signs or alarms has no F1"
    assert table["errors"].tolist() == [2, 0, 0]
    assert table.loc["a", "box_fit"] == pytest.approx(1.0), "the hit on a fits its sign exactly"
    assert np.isnan(table.loc["c", "box_fit"])
    assert table.loc["a", "combined"] == pytest.approx((6 / 10 + 2 / 4) / 2)
    assert np.isnan(table.loc["c", "combined"])


def test_extreme_frames_rank_by_score_and_break_ties_by_errors():
    table = pd.DataFrame(
        {
            "frame_id": ["a", "b", "c", "d", "e"],
            "score": [0.9, 0.2, 0.2, np.nan, 0.5],
            "found": [1, 0, 0, 0, 1],
            "box_fit": [0.8, np.nan, np.nan, np.nan, 0.7],
            "errors": [0, 1, 4, 0, 2],
            "step": [0, 100, 200, 300, 400],
        }
    )
    chosen = extreme_frames(table, "score", count=2)
    assert chosen["frame_id"].tolist() == ["a", "e", "c", "b"]
    assert chosen["rank"].tolist() == ["best", "best", "worst", "worst"]


def test_a_tie_at_the_top_goes_to_more_signs_found_in_tighter_boxes():
    table = pd.DataFrame(
        {
            "frame_id": ["a", "b", "c", "d"],
            "score": [1.0, 1.0, 1.0, 1.0],
            "found": [1, 3, 3, 2],
            "box_fit": [0.95, 0.70, 0.85, 0.90],
            "errors": [0, 0, 0, 0],
            "step": [0, 100, 200, 300],
        }
    )
    chosen = extreme_frames(table, "score", count=3)
    assert chosen.loc[chosen["rank"] == "best", "frame_id"].tolist() == ["c", "b", "d"]


def test_extreme_frames_show_different_moments():
    table = pd.DataFrame(
        {
            "frame_id": ["a", "b", "c", "d"],
            "score": [0.9, 0.8, 0.7, 0.1],
            "found": [1, 1, 1, 0],
            "box_fit": [0.9, 0.9, 0.9, np.nan],
            "errors": [0, 0, 0, 0],
            "step": [10, 12, 60, 11],
        }
    )
    chosen = extreme_frames(table, "score", count=2, gap=25)
    # b is two steps from a, so the second best is c; d is the worst, then c.
    assert chosen["frame_id"].tolist() == ["a", "c", "d", "c"]


def test_frame_titles_say_how_the_frame_went():
    chosen = pd.DataFrame(
        {"variation": ["fog", "rain"], "step": [12, 5], "road_iou": [0.456, 0.9]}
    ).assign(found=[1, 0], signs=[3, 0], false_alarms=[2, 1], box_fit=[0.812, np.nan])
    assert frame_titles(chosen) == [
        "fog, step 12: road IoU 0.46, 1 of 3 signs found (box IoU 0.81), 2 false alarms",
        "rain, step 5: road IoU 0.90, 0 of 0 signs found, 1 false alarm",
    ]


def test_the_threshold_sweep_trades_recall_for_precision():
    sweep = threshold_sweep(make_predictions(), SIGNS, thresholds=(0.2, 0.7)).set_index("threshold")
    # At 0.2: three hits (the 0.3 duplicate on frame b is a false alarm), two false alarms.
    assert sweep.loc[0.2, "recall"] == pytest.approx(2 / 3)
    assert sweep.loc[0.2, "precision"] == pytest.approx(2 / 4)
    assert sweep.loc[0.7, "recall"] == pytest.approx(2 / 3)
    assert sweep.loc[0.7, "precision"] == pytest.approx(1.0)


def test_reliability_compares_confidence_with_the_hit_rate():
    table, error = detection_reliability(make_predictions(), SIGNS, bins=2)
    # Below 0.5: the 0.3 duplicate, a miss. From 0.5: hits at 0.9 and 0.8, a false alarm at 0.6.
    assert table["detections"].tolist() == [1, 3]
    assert table["hit rate"].tolist() == pytest.approx([0.0, 2 / 3])
    assert table["mean confidence"].tolist() == pytest.approx([0.3, (0.9 + 0.6 + 0.8) / 3])
    gaps = [abs(0.3 - 0.0) * 1, abs((0.9 + 0.6 + 0.8) / 3 - 2 / 3) * 3]
    assert error == pytest.approx(sum(gaps) / 4)


def test_recall_by_size_counts_found_signs_per_class():
    described = pd.DataFrame(
        {"size": pd.Categorical(["small", "large", "small"], ["small", "medium", "large"])},
        index=[10, 11, 12],
    )
    found = pd.Series([True, False, False], index=[10, 11, 12])
    table = recall_by(described, found, "size")
    assert table.index.tolist() == ["small", "medium", "large"]
    assert table.loc["small", ["signs", "found"]].tolist() == [2, 1]
    assert table.loc["small", "recall"] == pytest.approx(0.5)
    assert table.loc["medium", "signs"] == 0 and np.isnan(table.loc["medium", "recall"])
    scores = {"sign_ap_small": 0.2, "sign_ap_medium": np.nan, "sign_ap_large": 0.7}
    assert size_scores(described, found, scores)["ap"].tolist() == pytest.approx(
        [0.2, np.nan, 0.7], nan_ok=True
    )


def test_scores_cover_the_tasks_the_network_has():
    both = score_predictions(make_predictions(), SIGNS)
    assert {"sign_ap50", "sign_map", "road_iou", "miou", "pixel_accuracy"} <= set(both)
    assert both["road_iou"] == pytest.approx(11 / (11 + 3 + 2))
    signs_only = score_predictions(make_predictions(counts=False), SIGNS)
    assert "road_iou" not in signs_only and "sign_ap50" in signs_only


def test_scores_by_group_score_each_group_on_its_own_frames():
    groups = pd.Series({"a": "clone", "b": "fog", "c": "fog"})
    table = scores_by_group(make_predictions(), SIGNS, groups)
    assert table.index.tolist() == ["clone", "fog"]
    assert table.loc["fog", "sign_ap50"] == pytest.approx(1.0)
    assert table.loc["clone", "road_iou"] == pytest.approx(6 / 10)


def test_assignment_names_the_sign_each_detection_took():
    from driving_scenes.modeling.evaluate import assign_detections

    truth = np.array([[0.0, 0, 10, 10], [20.0, 0, 30, 10]])
    boxes = np.array([[21.0, 0, 31, 10], [0.0, 0, 10, 10], [1.0, 0, 11, 10]])
    assigned = assign_detections(boxes, np.array([0.9, 0.8, 0.7]), truth)
    assert assigned.tolist() == [1, 0, -1], "the third box finds its sign already taken"


def test_sign_outcomes_mark_each_true_sign_found_or_missed():
    from driving_scenes.modeling.evaluate import sign_outcomes

    found = sign_outcomes(make_predictions(), SIGNS, score_threshold=0.5)
    assert found.tolist() == [True, False, True]
    only_b = sign_outcomes(make_predictions().subset(np.array([False, True, False])), SIGNS, 0.5)
    assert only_b.index.tolist() == [2] and only_b.tolist() == [True]


def test_box_kinds_draw_hits_misses_and_false_alarms():
    from driving_scenes.modeling.evaluate import box_kinds

    truth = np.array([[0.0, 0, 10, 30], [50.0, 0, 60, 30]])
    boxes = np.array([[0.0, 0, 10, 30], [100.0, 0, 110, 30], [50.0, 0, 60, 30]], dtype=np.float32)
    kinds = box_kinds(boxes, np.array([0.9, 0.6, 0.2]), truth, score_threshold=0.5)
    assert [kind for _, kind in kinds] == ["hit", "false", "miss"]
    np.testing.assert_array_equal(kinds[2][0], truth[1])


def test_runs_are_compared_per_frame_set_with_the_seed_range():
    validation = pd.DataFrame(
        {"sign_ap50": [0.9, 0.8, 0.7], "road_iou": [0.95, 0.97, 0.9], "score": [1, 1, 1]},
        index=["seed42", "seed43", "sum"],
    )
    test = validation[["sign_ap50", "road_iou"]] - 0.2
    table, band = compare_runs({"validation": validation, "test": test}, ["seed42", "seed43"])
    assert table.columns.tolist() == [
        ("validation", "sign_ap50"),
        ("validation", "road_iou"),
        ("test", "sign_ap50"),
        ("test", "road_iou"),
    ]
    assert band[("validation", "sign_ap50")].tolist() == pytest.approx([0.8, 0.9])
    assert band[("test", "road_iou")].tolist() == pytest.approx([0.75, 0.77])


def test_a_fixed_mask_is_scored_against_every_frame_s_road(indexed):
    from tests.conftest import HEIGHT, ROAD_TOP, WIDTH

    frames, _, label_dir = indexed
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[ROAD_TOP - 2 :] = True
    counts = fixed_mask_counts(mask, frames.head(2), label_dir)
    road = (HEIGHT - ROAD_TOP) * WIDTH
    # Two rows of sky above the road are called road too; six pixels are unlabeled.
    assert counts.tolist() == [[road, 2 * WIDTH, HEIGHT * WIDTH - road - 2 * WIDTH - 6, 0]] * 2


def test_box_fit_is_the_mean_iou_of_each_box_with_its_sign():
    boxes = np.array([[0.0, 0, 10, 10], [0.0, 0, 10, 20]])
    truth = np.array([[0.0, 0, 10, 10], [0.0, 0, 10, 10]])
    assert box_fit(boxes, truth) == pytest.approx((1.0 + 0.5) / 2)
    assert np.isnan(box_fit(np.zeros((0, 4)), np.zeros((0, 4))))


def test_the_target_recall_picks_the_most_precise_threshold_that_still_reaches_it():
    sweep = pd.DataFrame(
        {
            "threshold": [0.5, 0.6, 0.9, 0.95],
            "precision": [0.6, 0.7, 0.9, 0.95],
            "recall": [0.97, 0.95, 0.90, 0.80],
            "f1": [0.74, 0.81, 0.90, 0.87],
        }
    )
    points = operating_points(sweep, target_recall=0.95)
    assert points.to_dict() == {"target recall": 0.6, "best F1": 0.9}
    with pytest.raises(ValueError, match="reaches a recall"):
        operating_points(sweep, target_recall=0.99)


def test_scores_at_the_operating_points_come_one_row_per_rule():
    points = pd.Series({"target recall": 0.2, "best F1": 0.7}, name="threshold")
    table = scores_at(make_predictions(), SIGNS, points)
    assert table.index.tolist() == ["target recall", "best F1"]
    assert table.loc["best F1", "precision"] == pytest.approx(1.0)
    assert table.loc["target recall", "recall"] == pytest.approx(2 / 3)


def test_a_loose_box_counts_at_iou_0_3_and_not_at_0_5():
    signs = pd.DataFrame(
        {"frame_id": ["a"], "x_min": [0.0], "y_min": [0.0], "x_max": [10.0], "y_max": [10.0]}
    )
    # A box two and a half times the sign's width: an IoU of 100 / 250 = 0.4.
    loose = Predictions(
        tasks=("signs",),
        frame_ids=np.array(["a"]),
        counts=None,
        boxes=np.array([[0.0, 0, 25, 10]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        box_frame=np.array([0]),
    )
    table = ap_by_size_at(loose, signs, levels=(0.3, 0.5))
    assert table.loc[0.3, "all"] == pytest.approx(1.0)
    assert table.loc[0.5, "all"] == pytest.approx(0.0)
    assert table.loc[0.3, "small"] == pytest.approx(1.0)
    assert np.isnan(table.loc[0.3, "large"]), "no large sign to score"


def test_detections_are_counted_by_the_size_of_their_own_box():
    table = detections_by_size(make_predictions(), SIGNS, score_threshold=0.5)
    # Kept: two hits and one false alarm, all 300 square pixels, so small.
    assert table.loc["small", ["detections", "hits", "false alarms"]].tolist() == [3, 2, 1]
    assert table.loc["small", "precision"] == pytest.approx(2 / 3)
    assert table.loc["large", "detections"] == 0 and np.isnan(table.loc["large", "precision"])


def test_gradnorm_gives_the_slower_task_more_than_an_equal_share():
    history = pd.DataFrame(
        {
            "epoch": [1, 2],
            "train_loss_classifier": [0.6, 0.45],
            "train_loss_box_reg": [0.4, 0.30],
            "train_loss_road": [0.2, 0.05],
            "train_loss": [1.2, 0.8],
        }
    )
    pulls = pd.DataFrame(
        {"epoch": [0, 0, 1], "pull_signs": [3.0, 3.0, 9.0], "pull_road": [1.0, 1.0, 1.0]}
    )
    table = gradnorm_shares(history, pulls, alphas=(0.0, 1.0))
    # Epoch 2: signs at 0.75 of their start, road at 0.25; relative rates 1.5 and 0.5.
    assert table.loc[2, "GradNorm, alpha 0"] == pytest.approx(0.5)
    assert table.loc[2, "GradNorm, alpha 1"] == pytest.approx(0.5 / (0.5 + 1.5))
    assert table.loc[1, "GradNorm, alpha 1"] == pytest.approx(0.5)
    assert table["plain sum (measured)"].tolist() == pytest.approx([0.25, 0.1])
    assert table.loc[2, "road loss over epoch 1"] == pytest.approx(0.25)


def test_two_configurations_are_compared_row_by_row_against_the_noise():
    first = pd.DataFrame({"ap": [0.60, 0.62, 0.64], "iou": [0.80, 0.82, 0.81]}, index=[42, 43, 44])
    second = pd.DataFrame({"ap": [0.65, 0.66, 0.70], "iou": [0.81, 0.80, 0.82]}, index=[42, 43, 44])
    table = side_by_side(first, second, ("balanced", "sum"), ["ap", "iou"])
    assert table.index.tolist() == [42, 43, 44, "mean"]
    assert table.loc[43, ("ap", "difference")] == pytest.approx(0.04)
    assert table.loc["mean", ("ap", "sum")] == pytest.approx(0.67)
    verdicts = gain_verdicts(table, pd.Series({"ap": 0.02, "iou": 0.02}))
    assert bool(verdicts.loc["ap", "gain beyond the noise"])
    assert verdicts.loc["ap", "rows improved"] == "3 of 3"
    assert not verdicts.loc["iou", "gain beyond the noise"], "one seed got worse"


def test_two_level_column_names_are_joined_for_a_csv():
    table = pd.DataFrame({("ap", "sum"): [1.0], ("ap", "difference"): [0.1], "seed": [42]})
    assert flat_columns(table).columns.tolist() == ["ap sum", "ap difference", "seed"]
