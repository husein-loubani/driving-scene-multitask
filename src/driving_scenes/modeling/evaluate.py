"""
Scores read from stored predictions, and the analyses built on them.

Every function here works from a `predict.Predictions`, the detections and
road counts a run produced once, so any group of frames, a rendering, a size
class or a single frame is scored without running the network again. The
exceptions draw a handful of frames for the figures.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.classification import binary_calibration_error
from torchvision.ops import box_iou

from driving_scenes.config import (
    CALIBRATION_BINS,
    COCO_SIZE_EDGES,
    EXTREME_STEP_GAP,
    GRADNORM_ALPHAS,
    LABEL_DIR,
    LOOSE_MATCH_IOU,
    MATCH_IOU,
    RAW_DIR,
    ROAD_THRESHOLD,
    SCORE_THRESHOLDS,
    TARGET_RECALL,
)
from driving_scenes.dataset import (
    BOX_COLUMNS,
    boxes_by_frame,
    frame_tensor,
    load_image,
    load_labels,
    road_target,
)
from driving_scenes.exploration import SIZE_NAMES
from driving_scenes.modeling.metrics import road_counts, road_scores, sign_metric, sign_scores
from driving_scenes.modeling.model import ROAD_LOSS, MultiTaskRCNN
from driving_scenes.modeling.predict import Predictions, device


def truth_by_frame(frame_ids: np.ndarray, signs: pd.DataFrame) -> list[dict[str, torch.Tensor]]:
    """The true sign boxes of each frame, in the detector's format."""
    boxes = boxes_by_frame(signs[signs["frame_id"].isin(set(frame_ids))])
    empty = np.zeros((0, 4), np.float32)
    return [
        {
            "boxes": torch.tensor(boxes.get(frame_id, empty)),
            "labels": torch.ones(len(boxes.get(frame_id, empty)), dtype=torch.int64),
        }
        for frame_id in frame_ids
    ]


def score_predictions(predictions: Predictions, signs: pd.DataFrame) -> dict[str, float]:
    """Every sign and road score of a set of predictions; a task the network lacks is left out."""
    scores: dict[str, float] = {}
    if "signs" in predictions.tasks:
        metric = sign_metric()
        metric.update(predictions.detections(), truth_by_frame(predictions.frame_ids, signs))
        scores |= {f"sign_{name}": value for name, value in sign_scores(metric).items()}
    if "road" in predictions.tasks:
        scores |= road_scores(predictions.counts)
    return scores


def scores_by_group(
    predictions: Predictions, signs: pd.DataFrame, groups: pd.Series
) -> pd.DataFrame:
    """
    Scores per group of frames, one row per group.

    `groups` maps each frame id to its group, such as the rendering.
    """
    labels = groups.reindex(predictions.frame_ids).to_numpy()
    rows = {
        group: score_predictions(predictions.subset(labels == group), signs)
        for group in pd.unique(labels)
    }
    return pd.DataFrame(rows).T


def compare_runs(
    scores: dict[str, pd.DataFrame], seeds: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The AP50 and road IoU of every run on each frame set, and their range over the recipe's seeds.

    `scores` maps a frame set's name, such as "validation" or "test", to a
    table with one row per run and `sign_ap50` and `road_iou` columns. Both
    results carry a two-level column index (frame set, score), as `plots.plot_runs`
    reads it; the range has a `min` and a `max` row.
    """
    columns = ["sign_ap50", "road_iou"]
    table = pd.concat({name: frame[columns] for name, frame in scores.items()}, axis=1)
    return table, table.loc[seeds].agg(["min", "max"])


def assign_detections(
    boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray, iou: float = MATCH_IOU
) -> np.ndarray:
    """
    For each detection, the index of the sign it hits, or -1 when it hits none.

    Detections are matched greedily from the most confident down: a detection
    hits the sign it overlaps most among those no more confident detection has
    taken, if that overlap reaches `iou`. This is the rule COCO uses.
    """
    assigned = np.full(len(boxes), -1)
    if not len(boxes) or not len(truth):
        return assigned
    overlap = box_iou(
        torch.tensor(boxes, dtype=torch.float32), torch.tensor(truth, dtype=torch.float32)
    ).numpy()
    taken = np.zeros(len(truth), dtype=bool)
    for row in np.argsort(-scores, kind="stable"):
        candidates = np.where(taken, -1.0, overlap[row])
        best = int(np.argmax(candidates))
        if candidates[best] >= iou:
            assigned[row] = best
            taken[best] = True
    return assigned


def match_detections(
    boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray, iou: float = MATCH_IOU
) -> np.ndarray:
    """Which detections hit a sign, one boolean per detection in the order given."""
    return assign_detections(boxes, scores, truth, iou) >= 0


def sign_outcomes(
    predictions: Predictions,
    sign_table: pd.DataFrame,
    score_threshold: float,
    iou: float = MATCH_IOU,
) -> pd.Series:
    """Whether each true sign of the predicted frames was found, indexed like `sign_table`."""
    row_of = {frame_id: row for row, frame_id in enumerate(predictions.frame_ids)}
    kept = predictions.scores >= score_threshold
    found = pd.Series(False, index=sign_table.index, name="found")
    for frame_id, group in sign_table[sign_table["frame_id"].isin(row_of)].groupby("frame_id"):
        mine = kept & (predictions.box_frame == row_of[frame_id])
        assigned = assign_detections(
            predictions.boxes[mine],
            predictions.scores[mine],
            group[BOX_COLUMNS].to_numpy(dtype=np.float32),
            iou,
        )
        found.loc[group.index[assigned[assigned >= 0]]] = True
    return found[sign_table["frame_id"].isin(row_of)]


def frame_scores(
    predictions: Predictions, signs: pd.DataFrame, score_threshold: float, iou: float = MATCH_IOU
) -> pd.DataFrame:
    """
    One row per frame: its road IoU and how its signs fared at a confidence threshold.

    A sign is found when a detection at or above the threshold hits it; a
    detection at or above the threshold that hits nothing is a false alarm.
    `box_fit` is the mean IoU of the hits with the signs they found, how
    tightly the boxes fit, and is missing in a frame without a hit.
    """
    truth = truth_by_frame(predictions.frame_ids, signs)
    kept = predictions.scores >= score_threshold
    rows = []
    for row, frame_id in enumerate(predictions.frame_ids):
        mine = kept & (predictions.box_frame == row)
        true_boxes = truth[row]["boxes"].numpy()
        boxes = predictions.boxes[mine]
        assigned = assign_detections(boxes, predictions.scores[mine], true_boxes, iou)
        hits = assigned >= 0
        found, alarms = int(hits.sum()), int((~hits).sum())
        rows.append(
            {
                "frame_id": frame_id,
                "signs": len(true_boxes),
                "found": found,
                "missed": len(true_boxes) - found,
                "false_alarms": alarms,
                "box_fit": box_fit(boxes[hits], true_boxes[assigned[hits]]),
            }
        )
    table = pd.DataFrame(rows)
    table["errors"] = table["missed"] + table["false_alarms"]
    table["sign_f1"] = 2 * table["found"] / (2 * table["found"] + table["errors"])
    if predictions.counts is not None:
        tp, fp, _, fn = predictions.counts.T.astype(float)
        union = tp + fp + fn
        table["road_iou"] = np.divide(tp, union, out=np.ones_like(tp), where=union > 0)
        # Frames with no sign and no false alarm have no F1, so they get no combined score.
        table["combined"] = (table["road_iou"] + table["sign_f1"]) / 2
    return table


def box_fit(boxes: np.ndarray, truth: np.ndarray) -> float:
    """The mean IoU of each box with the sign in the same row of `truth`; missing without a box."""
    if not len(boxes):
        return np.nan
    overlap = box_iou(
        torch.tensor(boxes, dtype=torch.float32), torch.tensor(truth, dtype=torch.float32)
    )
    return float(overlap.diagonal().mean())


def distinct_moments(ranked: pd.DataFrame, count: int, gap: int) -> pd.DataFrame:
    """The first `count` rows whose steps lie at least `gap` apart, in the order given."""
    chosen: list[int] = []
    for index, step in zip(ranked.index, ranked["step"], strict=True):
        if all(abs(step - ranked.at[other, "step"]) >= gap for other in chosen):
            chosen.append(index)
            if len(chosen) == count:
                break
    return ranked.loc[chosen]


def extreme_frames(
    table: pd.DataFrame, column: str, count: int, gap: int = EXTREME_STEP_GAP
) -> pd.DataFrame:
    """
    The `count` best frames by one score, best first, then the `count` worst, worst first.

    Frames without the score are left out. Many frames tie on a perfect or a
    zero sign F1, so ties are broken by what the network did: more signs found
    rank higher, then tighter boxes (`box_fit`), then fewer errors. The best of
    a tie is the frame with the most signs found in the tightest boxes, and
    the worst the frame with the most errors. Neighboring frames and the
    renderings of one moment are near-copies, so the frames chosen at each end
    lie at least `gap` steps apart.
    """
    ranked = table.dropna(subset=[column]).sort_values(
        [column, "found", "box_fit", "errors", "frame_id"],
        ascending=[False, False, False, True, True],
        na_position="last",
    )
    best = distinct_moments(ranked, count, gap).assign(rank="best")
    worst = distinct_moments(ranked.iloc[::-1], count, gap).assign(rank="worst")
    return pd.concat([best, worst])


def frame_titles(chosen: pd.DataFrame) -> list[str]:
    """A title per frame: its rendering and step, its road IoU and how its signs fared."""
    return [
        f"{row.variation}, step {row.step}: road IoU {row.road_iou:.2f}, "
        f"{row.found} of {row.signs} signs found"
        f"{f' (box IoU {row.box_fit:.2f})' if row.found else ''}, "
        f"{row.false_alarms} false alarm{'' if row.false_alarms == 1 else 's'}"
        for row in chosen.itertuples()
    ]


def detection_hits(
    predictions: Predictions, signs: pd.DataFrame, iou: float = MATCH_IOU
) -> np.ndarray:
    """
    Whether each stored detection hits a sign, with every stored detection matched.

    A detection's hit does not depend on less confident detections, so the
    hits found here hold at any higher confidence threshold as well.
    """
    truth = truth_by_frame(predictions.frame_ids, signs)
    hits = np.zeros(len(predictions.scores), dtype=bool)
    for row in range(len(predictions.frame_ids)):
        mine = np.flatnonzero(predictions.box_frame == row)
        hits[mine] = match_detections(
            predictions.boxes[mine], predictions.scores[mine], truth[row]["boxes"].numpy(), iou
        )
    return hits


def threshold_sweep(
    predictions: Predictions,
    signs: pd.DataFrame,
    thresholds=SCORE_THRESHOLDS,
    iou: float = MATCH_IOU,
) -> pd.DataFrame:
    """Precision, recall and F1 over all frames at each confidence threshold."""
    total_signs = int(signs["frame_id"].isin(set(predictions.frame_ids)).sum())
    hits = detection_hits(predictions, signs, iou)
    rows = []
    for threshold in thresholds:
        kept = predictions.scores >= threshold
        found = int((hits & kept).sum())
        alarms = int((~hits & kept).sum())
        precision = found / max(found + alarms, 1)
        recall = found / max(total_signs, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        rows.append({"threshold": threshold, "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)


def operating_points(sweep: pd.DataFrame, target_recall: float = TARGET_RECALL) -> pd.Series:
    """
    The confidence thresholds two rules pick from a validation sweep.

    "target recall" is the highest threshold that still finds `target_recall`
    of the signs, the most precision a car can have without missing more signs
    than that. "best F1" is the threshold with the best F1, which weighs a
    missed sign and a false alarm alike.
    """
    reaching = sweep[sweep["recall"] >= target_recall]
    if reaching.empty:
        raise ValueError(f"no threshold of the sweep reaches a recall of {target_recall}")
    best = sweep.loc[sweep["f1"].idxmax(), "threshold"]
    return pd.Series(
        {"target recall": float(reaching["threshold"].max()), "best F1": float(best)},
        name="threshold",
    )


def scores_at(predictions: Predictions, signs: pd.DataFrame, thresholds: pd.Series) -> pd.DataFrame:
    """Precision, recall and F1 at each threshold of `operating_points`, one row per rule."""
    return threshold_sweep(predictions, signs, tuple(thresholds)).set_index(thresholds.index)


def ap_by_size_at(
    predictions: Predictions,
    signs: pd.DataFrame,
    levels: Sequence[float] = (LOOSE_MATCH_IOU, MATCH_IOU),
) -> pd.DataFrame:
    """
    Sign AP at each IoU level a hit needs, over all signs and per COCO size class.

    Lowering the level forgives boxes that find a sign but fit it loosely, so
    the rise in AP from 0.5 to 0.3 measures how much a size class loses to
    loose boxes rather than to signs not found at all.
    """
    detections = predictions.detections()
    truth = truth_by_frame(predictions.frame_ids, signs)
    rows = {}
    for level in levels:
        metric = sign_metric(iou_thresholds=(level,))
        metric.update(detections, truth)
        result = metric.compute()
        rows[level] = {"all": float(result["map"])} | {
            size: float(result[f"map_{size}"]) for size in SIZE_NAMES
        }
    table = pd.DataFrame(rows).T.rename_axis("IoU a hit needs")
    return table.where(table >= 0)


def detections_by_size(
    predictions: Predictions, signs: pd.DataFrame, score_threshold: float, iou: float = MATCH_IOU
) -> pd.DataFrame:
    """
    The detections at or above a threshold per COCO size class of their own box.

    COCO's AP for a size class counts the false alarms of that size against
    it, so a class can find its signs as often as another and still score a
    lower AP because more of its detections hit nothing.
    """
    hits = detection_hits(predictions, signs, iou)
    kept = predictions.scores >= score_threshold
    boxes = predictions.boxes[kept]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    size = pd.cut(area, [0, *COCO_SIZE_EDGES, np.inf], labels=SIZE_NAMES, right=False)
    grouped = pd.Series(hits[kept]).groupby(size, observed=False)
    table = pd.DataFrame({"detections": grouped.size(), "hits": grouped.sum()})
    table["false alarms"] = table["detections"] - table["hits"]
    table["precision"] = table["hits"] / table["detections"].where(table["detections"] > 0)
    return table.rename_axis("size of the detection")


def detection_reliability(
    predictions: Predictions,
    signs: pd.DataFrame,
    bins: int = CALIBRATION_BINS,
    iou: float = MATCH_IOU,
) -> tuple[pd.DataFrame, float]:
    """
    How far a detection's confidence can be read as the chance that it is a sign.

    Returns, per confidence bin, the detections, their mean confidence and the
    share of them that hit a sign, plus the expected calibration error over
    all detections (torchmetrics, the gap between confidence and hit rate
    averaged over the bins, weighted by their detections).
    """
    hits = detection_hits(predictions, signs, iou)
    table = pd.DataFrame(
        {
            "bin": pd.cut(predictions.scores, np.linspace(0, 1, bins + 1), include_lowest=True),
            "confidence": predictions.scores,
            "hit": hits,
        }
    )
    grouped = table.groupby("bin", observed=True)
    reliability = pd.DataFrame(
        {
            "detections": grouped.size(),
            "mean confidence": grouped["confidence"].mean(),
            "hit rate": grouped["hit"].mean(),
        }
    )
    error = binary_calibration_error(
        torch.from_numpy(predictions.scores.astype(np.float32)),
        torch.from_numpy(hits.astype(np.int64)),
        n_bins=bins,
        norm="l1",
    )
    return reliability, float(error)


def recall_by(described: pd.DataFrame, found: pd.Series, column: str) -> pd.DataFrame:
    """
    The signs, the signs found and the share found, per value of one column of `describe_signs`.

    `found` is indexed like the described signs, as `sign_outcomes` returns it.
    """
    table = described.loc[found.index].assign(found=found)
    grouped = table.groupby(column, observed=False)["found"]
    return pd.DataFrame({"signs": grouped.size(), "found": grouped.sum(), "recall": grouped.mean()})


def size_scores(
    described: pd.DataFrame, found: pd.Series, scores: dict[str, float]
) -> pd.DataFrame:
    """Per COCO size class: the signs, the share found at a threshold, and the class's COCO AP."""
    table = recall_by(described, found, "size")
    table["ap"] = [scores[f"sign_ap_{size}"] for size in table.index]
    return table


def fixed_mask_counts(
    mask: np.ndarray, frames: pd.DataFrame, label_dir: Path = LABEL_DIR
) -> np.ndarray:
    """
    Road counts per frame (tp, fp, tn, fn) for one fixed mask called road in every frame.

    The baseline a road head has to beat: a mask that knows where road usually
    is and looks at nothing.
    """
    called = torch.from_numpy(mask.astype(np.float32))[None]
    counts = [
        road_counts(called, torch.from_numpy(road_target(load_labels(frame_id, label_dir)))[None])
        for frame_id in frames["frame_id"]
    ]
    return torch.cat(counts).numpy()


def box_kinds(
    boxes: np.ndarray,
    scores: np.ndarray,
    truth: np.ndarray,
    score_threshold: float,
    iou: float = MATCH_IOU,
) -> list[tuple[np.ndarray, str]]:
    """
    Every box of a frame with what it was: a sign found, a sign missed or a false alarm.

    Detections below the threshold are not shown; a found sign is drawn with
    the detection's box, a missed one with its label box.
    """
    kept = scores >= score_threshold
    assigned = assign_detections(boxes[kept], scores[kept], truth, iou)
    drawn = [
        (box, "hit" if sign >= 0 else "false")
        for box, sign in zip(boxes[kept], assigned, strict=True)
    ]
    found = np.zeros(len(truth), dtype=bool)
    found[assigned[assigned >= 0]] = True
    return drawn + [(box, "miss") for box in truth[~found]]


@torch.no_grad()
def predict_some(
    model: MultiTaskRCNN, files: list[str], raw_dir: Path = RAW_DIR
) -> list[tuple[dict[str, np.ndarray], np.ndarray | None]]:
    """Detections and road probabilities for a handful of frames, to draw them."""
    target = device()
    model = model.to(target).eval()
    results = []
    for file in files:
        detections, road = model.predict([frame_tensor(file, raw_dir).to(target)])
        found = {name: value.cpu().numpy() for name, value in detections[0].items()}
        results.append((found, None if road is None else road[0].cpu().numpy()))
    return results


def prediction_panels(
    model: MultiTaskRCNN,
    chosen: pd.DataFrame,
    signs: pd.DataFrame,
    score_threshold: float,
    titles: list[str],
    raw_dir: Path = RAW_DIR,
    label_dir: Path = LABEL_DIR,
) -> list[dict]:
    """
    Panels for `plots.frame_panels`: each frame with its road calls and its boxes.

    Road pixels are colored by how the call went, and boxes by whether they
    found a sign, missed one or raised a false alarm.
    """
    from driving_scenes.plots import road_overlay

    truth = boxes_by_frame(signs[signs["frame_id"].isin(set(chosen["frame_id"]))])
    empty = np.zeros((0, 4), np.float32)
    panels = []
    outputs = predict_some(model, chosen["file"].tolist(), raw_dir)
    for frame_id, file, (found, probability), title in zip(
        chosen["frame_id"], chosen["file"], outputs, titles, strict=True
    ):
        image = load_image(file, raw_dir)
        road = road_target(load_labels(frame_id, label_dir))
        predicted = None if probability is None else probability >= ROAD_THRESHOLD
        kinds = box_kinds(
            found["boxes"], found["scores"], truth.get(frame_id, empty), score_threshold
        )
        panels.append(
            {"image": road_overlay(image, predicted, road), "title": title, "boxes": kinds}
        )
    return panels


def gradnorm_shares(
    history: pd.DataFrame, sum_pulls: pd.DataFrame, alphas: Sequence[float] = GRADNORM_ALPHAS
) -> pd.DataFrame:
    """
    The road's share of the gradient into the backbone, per epoch, under each way of weighting.

    The share is the road's gradient norm over the sum of both tasks' norms.
    For the plain sum it is measured, from the pulls of a run trained with the
    plain sum (`sum_pulls`). GradNorm (Chen et al. 2018) aims each task's norm
    at the mean norm times r ** alpha, where r is the task's loss over its loss
    at the start, divided by the mean of that ratio over the tasks; the road's
    share is then r_road ** alpha / (r_road ** alpha + r_signs ** alpha). Alpha
    zero gives one half, the equal balancing of this project; a larger alpha
    gives more of the gradient to the task whose loss has fallen least.
    `history` is a stage's `read_history`, whose first epoch stands in for the
    start.
    """
    road = history[f"train_{ROAD_LOSS}"]
    detection = [name for name in history if name.startswith("train_loss_") and name != road.name]
    signs = history[detection].sum(axis=1)
    ratio = pd.DataFrame({"signs": signs / signs.iloc[0], "road": road / road.iloc[0]})
    relative = ratio.div(ratio.mean(axis=1), axis=0)
    table = pd.DataFrame(
        {
            "sign loss over epoch 1": ratio["signs"],
            "road loss over epoch 1": ratio["road"],
        }
    )
    for alpha in alphas:
        weighted = relative**alpha
        table[f"GradNorm, alpha {alpha:g}"] = weighted["road"] / weighted.sum(axis=1)
    table.index = history["epoch"].to_numpy()
    pulls = sum_pulls.assign(epoch=sum_pulls["epoch"] + 1).groupby("epoch")
    medians = pulls[["pull_signs", "pull_road"]].median()
    table["plain sum (measured)"] = medians["pull_road"] / medians.sum(axis=1)
    return table.rename_axis("epoch")


def side_by_side(
    first: pd.DataFrame, second: pd.DataFrame, labels: tuple[str, str], columns: Sequence[str]
) -> pd.DataFrame:
    """
    Two tables with the same rows, such as seeds or worlds, compared score by score.

    For each score: the first table's value, the second's, and the second minus
    the first, with a last row holding the means.
    """
    parts = {}
    for column in columns:
        parts[(column, labels[0])] = first[column]
        parts[(column, labels[1])] = second[column]
        parts[(column, "difference")] = second[column] - first[column]
    table = pd.DataFrame(parts)
    table.loc["mean"] = table.mean()
    return table


def gain_verdicts(table: pd.DataFrame, noise: pd.Series) -> pd.DataFrame:
    """
    Whether the second configuration of `side_by_side` beats the first beyond the noise.

    `noise` holds, per score, the run-to-run range of one configuration over
    its seeds. A gain counts only when every row improves and the mean
    difference exceeds that range.
    """
    rows = {}
    for column in noise.index:
        differences = table[(column, "difference")].drop("mean")
        mean = differences.mean()
        rows[column] = {
            "mean difference": mean,
            "rows improved": f"{int((differences > 0).sum())} of {len(differences)}",
            "seed range": noise[column],
            "gain beyond the noise": bool((differences > 0).all() and mean > noise[column]),
        }
    return pd.DataFrame(rows).T


def flat_columns(table: pd.DataFrame) -> pd.DataFrame:
    """The table with two-level column names joined into one, as a CSV file needs them."""
    names = [" ".join(map(str, name)) if isinstance(name, tuple) else name for name in table]
    return table.set_axis(names, axis=1)
