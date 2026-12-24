# RoadSense: Multi-Task Driving Perception

**Module 4, Sprint 4: Detection and segmentation** | Turing College, Data Science Program

One network that, in a single forward pass, puts a box around every traffic sign and marks every road pixel of a driving frame: the two-task version of the shared-backbone "HydraNets" the brief points to. The network is a Faster R-CNN with a ResNet-50 feature pyramid and COCO weights, with a road head (the semantic branch of Panoptic FPN) on the same pyramid. It trains in two stages, heads first and then the backbone, with each task's gradient into the shared backbone scaled to the same size, and it is tested on a driving world it never saw.

Dataset: [Virtual KITTI 1.3.1](https://datasetninja.com/virtual-kitti#download) (Gaidon et al. 2016), the Dataset Ninja copy the brief links: 21,260 RGB frames of 1242 x 375 pixels from five KITTI driving videos rebuilt in the Unity game engine, each rendered ten ways (the original, four camera angles, fog, morning, overcast, rain and sunset), with a class for every pixel. The frames and their labels take about 15 GB and are not in the repository; the notebook downloads them on its first run, no account needed.

**If the download link has expired:** `ARCHIVE_URL` in `config.py` is a signed link, and signed links expire. Copy the current link from the download button of the [Dataset Ninja page](https://datasetninja.com/virtual-kitti#download) into `ARCHIVE_URL`, or download the tar by hand and extract the RGB third yourself: every `img/rgb_*.png` into `data/raw/virtual_kitti/img/`, every `ann/rgb_*.png.json` into `data/raw/virtual_kitti/ann/` and `meta.json` into `data/raw/virtual_kitti/`. Then write `done` into `data/raw/virtual_kitti/download_offset.txt`, and the notebook only counts the files (it expects 21,260 of each).

---

## Result

Test world: world 0001, a town street the network never trained on.

| Network | Frames | Sign AP50 | Sign mAP | Road IoU | Road precision | Road recall | ms per frame, RTX 3090 | ms per frame, Apple M4 |
|---|---|---|---|---|---|---|---|---|
| Fixed road mask (where road usually is, no network) | all 4,470 | | | 0.579 | 0.668 | 0.814 | | |
| **Two heads, learning rate 0.01 (carried forward)** | **all 4,470** | **0.656** | **0.415** | **0.827** | 0.832 | 0.993 | 24.9 | 176.7 |
| the same, three seeds | 447 moments | 0.671 to 0.690 | 0.427 to 0.446 | 0.824 to 0.840 | | | | |
| Starting recipe (learning rate 0.005), three seeds | 447 moments | 0.639 to 0.652 | 0.404 to 0.421 | 0.817 to 0.829 | | | | |
| the same without balancing (plain sum of the losses), three seeds | 447 moments | 0.668 to 0.683 | 0.446 to 0.456 | 0.812 to 0.820 | | | | |
| Signs only, same recipe | 447 moments | 0.692 | 0.473 | | | | 22.8 | 161.9 |
| Road only, same recipe | 447 moments | | | 0.842 | | | 15.6 | 102.7 |
| Heads on the frozen backbone | 447 moments | 0.325 | 0.147 | 0.856 | | | | |

The 447 moments are one rendering per moment of the test world, the frames every run is compared on; the network carried forward is also scored on all 4,470 frames. On the validation world the same network reaches an AP50 of 0.953 and a road IoU of 0.981. Latency is the median per frame, one frame at a time in 32-bit floats, on each machine's GPU.

Augmentation, judged on the three worlds the held-out networks never saw (one run each, starting recipe):

| World never trained on | Sign AP50, flip only | Sign AP50, augmented | Small-sign AP, flip only | Small-sign AP, augmented | Road IoU, flip only | Road IoU, augmented |
|---|---|---|---|---|---|---|
| 0002 | 0.665 | 0.685 | 0.165 | 0.168 | 0.910 | 0.919 |
| 0006 | 0.370 | 0.427 | 0.189 | 0.191 | 0.914 | 0.948 |
| 0020 | 0.421 | 0.422 | 0.189 | 0.209 | 0.845 | 0.865 |
| mean | 0.485 | 0.511 | 0.181 | 0.189 | 0.890 | 0.911 |

By the rule fixed before the runs (higher on all three worlds, with a mean gain above the recipe's seed range on test), the augmentation helps the AP50 (0.026 against 0.013) and the road IoU (0.021 against 0.012), while the small signs' gain (0.009) stays inside their range (0.021). The augmented runs trained on the Apple M4 GPU and their flip-only counterparts on the RTX 3090.

**What the project found:**

- **The world matters more than any choice of network:** every run loses 0.25 to 0.34 of AP50 and 0.07 to 0.18 of road IoU from validation to test, while the runs differ by a few hundredths. Networks tested on the other unseen worlds score 0.370 to 0.665 AP50, so the validation world (a quiet road through trees) is the easy exception rather than the test world being uniquely hard. Counting the signs shows why: world 0018 shows about ten different signs over its 339 moments, against 65 to 215 in the other development worlds, so a score on it rests on a handful of cases.
- **The road head calls the town's pavement road:** the road is almost never missed (recall 0.993), but 84.4% of the false road is terrain, the sidewalks and a paved square that the grassy training worlds never showed; the worst frames, with the camera turned toward that square, fall to a road IoU of 0.29 to 0.34.
- **At the recall a car needs, shop signs and billboards make up two thirds of the detections:** the threshold is set to keep 95% of the validation signs (0.60), since a missed sign costs more than a false alarm. On test it keeps 85.3% of the signs, but precision falls from 0.741 on validation to 0.335. The F1 threshold (0.93, on a grid refined to steps of 0.01 above 0.90) would nearly double the test precision (0.633) at the cost of a quarter of the signs (recall 0.748).
- **Small signs are the ones missed, and the posts are not why large signs score lower:** at the 0.60 threshold 67.0% of the small signs are found, against 95.3% of the medium and 95.6% of the large ones. Rescoring with a looser match (IoU 0.3 instead of 0.5) lifts the large signs' AP by only 0.032; their lower AP comes from large false alarms (56.9% of large detections hit a sign at the F1 threshold, against 65.1% of medium ones).
- **The balancing cost the signs and did not help the road on the test world:** over three seeds each, the plain sum of the losses scores a higher AP50 for every seed (0.668 to 0.683 against 0.639 to 0.652, a mean gain of 0.027 against a seed range of 0.013), while the mean road IoUs sit within the noise of each other (0.817 against 0.821). On validation the plain sum's road IoU was lower for every seed, which is why the rule fixed before the test kept the balancing; seed 42's pair, trained on one device, shows the same gain as the two pairs that crossed devices.
- **The balancing is GradNorm with α = 0:** without it the detector's gradient into the shared backbone is 3 to 12 times the road's, and the equal balancing gives the road half. GradNorm proper (Chen et al. 2018) gives less to the task that learns faster, which here is the road (its loss falls to 0.385 of the first epoch against 0.671 for the signs), so α from 0.5 to 1.5 would give the road 43% to 30%, between the equal balancing and the plain sum's 11.5%.
- **Augmentation aimed at the shift between worlds pays on unseen worlds:** zoom, shift and color changes on top of the flip raise AP50 on all three worlds the held-out networks never saw (by 0.026 on average, against a seed range of 0.013) and road IoU on all three (by 0.021, against 0.012), with the largest gains on world 0006; the small signs gain only 0.009, inside their noise.
- **Sharing costs each task a little and saves a third of the time:** on the test world each task trained alone beats the shared network (AP50 0.692 against 0.649, road IoU 0.842 against 0.817), while one pass saves 13.4 ms per frame on the RTX 3090 (87.9 ms on the Apple M4) against running both.
- **Fine-tuning the backbone pays on validation and costs the road in the town:** it adds 6.7 points of AP50 and 5.4 of road IoU on validation, yet the frozen backbone has one of the best road IoUs on test (0.856).
- **On validation, the learning rate was the one setting that mattered:** among the one-change variants judged by a rule fixed in advance (beat the recipe's three-seed mean by more than its range), doubling the stage-two learning rate to 0.01 won clearly and held over three seeds, and 0.02 was worse, so 0.01 sits inside the bracket. COCO's default anchors passed only just, with higher AP50 but looser boxes.
- **The confidence is not a probability:** the expected calibration error on validation is 0.171; detections above 0.9 are right 93.4% of the time, and those between 0.5 and 0.9 far less often than their confidence says, which is the range the recall-first threshold admits.

## How the project is built

```
download      the Dataset Ninja tar streamed over HTTP, keeping only the RGB frames and their
              annotations; resumes at the last complete file after a dropped connection
index         every frame decoded; every annotation's bitmaps turned into a label map (class per
              pixel, 255 unlabeled); 52,367 sign regions boxed; audit of sizes, tags and overlaps
partitions    by world: train 0002, 0006, 0020 (63% of moments) / validation 0018 (16%) / test 0001
              (21%), so renderings and neighboring frames never cross a partition
exploration   class shares, sign shapes, label agreement across renderings, repetition along a
              video, anchor coverage of the signs, the road ceilings of a mask head and a semantic
              head, a fixed-mask road baseline
network       Faster R-CNN, ResNet-50 FPN, COCO weights, anchors from 16 px with ratios up to 8,
              frames at their native 1242 x 375; Panoptic FPN's semantic branch as the road head
training      stage one: the heads on the frozen backbone (2 epochs); stage two: the FPN and ResNet
              stages 2 to 4 as well (6 epochs); SGD with momentum, warmup then cosine; each task's
              gradient into the backbone scaled to the same norm; one rendering per moment per epoch;
              32-bit floats; left-right flips, plus zoom, shift and color changes in the augmented
              held-out runs
comparison    three seeds; one-change variants (plain sum of the losses, learning rates 0.0025 to
              0.02, COCO anchors) judged by a rule fixed in advance; single-task and frozen baselines;
              the plain sum and the augmentation judged on test by rules fixed before their runs
evaluation    COCO AP (torchmetrics with pycocotools) and road IoU on the test world, by rendering
              and by sign size; threshold for 95% recall on validation; reliability; AP at a match
              IoU of 0.3; held-out worlds; false road by true class; latency on two GPUs; best and
              worst frames, ties broken by signs found and then by box fit
```

Validation runs optimistic for every network, and the held-out runs explain why: the validation world is the easiest of the five for the signs, with about ten different signs in its video, and it also chose each run's epoch. Validation still ranked the learning rates the way the test world does; the numbers to quote are the test numbers above. The split stays because every network was trained on it, and leave-one-world-out validation is the first recommendation below.

Every cached result (label maps, trained runs, predictions, latency) is stored with a fingerprint of the data, labels, starting weights, settings and seed that produced it, and of the code that computes it with every constant that code reads (`cache.code_digest`, docstrings and comments left out), so a change to any of them, a changed head or loss included, recomputes the result instead of reusing a stale one.

## Repository structure

```
.
├── data/
│   ├── raw/virtual_kitti/            <- frames and annotations, downloaded by the notebook (not tracked)
│   ├── interim/                      <- label maps, frame and sign tables, predictions (not tracked)
│   └── processed/                    <- every results table the notebook reports (tracked)
├── models/runs/                      <- every training run: checkpoint, log, pulls, settings (not tracked)
├── notebooks/
│   └── driving_scene_multitask.ipynb
├── src/driving_scenes/
│   ├── config.py                     <- every constant, path, threshold and hyperparameter
│   ├── cache.py                      <- fingerprints that key every cached result
│   ├── download.py                   <- resumable streaming download of the RGB frames and labels
│   ├── dataset.py                    <- annotation decoding, label maps, audit, partitions, the frame
│   │                                    dataset and its augmentation
│   ├── exploration.py                <- summaries, sign shapes, repetition, rendering agreement,
│   │                                    validation candidates, anchor coverage, mask ceilings
│   ├── plots.py                      <- every figure, returns a Figure
│   └── modeling/
│       ├── model.py                  <- the two-headed network, the road loss, what each stage trains
│       ├── metrics.py                <- road counts and IoU, COCO average precision
│       ├── train.py                  <- Lightning training, task balancing, fingerprinted runs
│       ├── experiments.py            <- every training run defined once, the variant rule
│       ├── predict.py                <- a run's predictions and road calls, computed once and fingerprinted
│       ├── latency.py                <- time per frame, kept per accelerator
│       ├── apple_gpu.py              <- routes RoIAlign's backward pass to the CPU on an Apple GPU
│       └── evaluate.py               <- scores by group, operating thresholds, calibration, AP by match
│                                        IoU, frame scores and their ties, GradNorm shares, paired runs
├── tests/                            <- 153 tests, one file per module, on synthetic data
├── references/data_dictionary.md
├── reports/figures/
├── pyproject.toml
└── uv.lock
```

## How to run

```bash
uv sync --extra dev
uv run jupyter lab notebooks/driving_scene_multitask.ipynb    # kernel: "Python 3 (ipykernel)"
```

Any other Python 3.10 or newer environment works too, such as a conda environment used across the course: run `pip install -e .` inside it, then pick its kernel. The device is detected with `torch.accelerator`, so the same code uses a CUDA GPU, an Apple GPU or the CPU.

**On an Apple GPU:** with PyTorch 2.13 and torchvision 0.28, the backward pass of RoIAlign on the Apple GPU returns wrong gradients (off by up to 80 times the gradient's size on a small case) and takes about five minutes per training batch. The notebook's setup cell routes that one backward pass to the CPU (`modeling/apple_gpu.py`) and prints its gap from the CPU gradient; with the route a training batch of four frames takes 2.4 s on an M4. The other operations stay on the GPU and match the CPU to float precision.

Or end to end from the command line:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/driving_scene_multitask.ipynb
```

A first run downloads about 15 GB (an hour or more, depending on the connection), decodes and indexes every frame (about a minute and a half with 15 processes), then trains 27 runs. The 21 runs of the first submission took 136 minutes on an RTX 3090 (about 2 minutes for each stage one and 5 to 10 minutes for each stage two), plus about 15 minutes of predictions; the six added after the review took about six hours on an Apple M4 GPU (13 to 16 minutes for each stage one and 67 to 92 minutes for each stage two). Every result is cached, so later runs repeat the whole analysis in about 4 minutes on the M4. The machine must stay awake while it trains.

Checks:

```bash
uv run pytest -q              # 153 tests
uv run ruff check .           # package, tests and notebook, line length included
uv run ruff format --check .
```

## What to improve next

- Validate on every development world in turn (leave-one-world-out, Gulrajani and Lopez-Paz 2021), so no single world, least of all one with ten signs, chooses the epoch, the learning rate and the threshold.
- Show the network town scenes with sidewalks, squares, shop signs and billboards (real KITTI or Cityscapes frames, or a driving simulator), so pavement and advertising are no longer unseen.
- Train the final recipe with the zoom, shift and color augmentation, which passed its rule on the unseen worlds at the starting learning rate with one run per split, and confirm it with three seeds.
- Retrain the final recipe without the equal balancing, once with the plain sum of the losses and once with GradNorm proper (α = 1), three seeds each, judged on held-out worlds.
- Give small signs more pixels, by feeding the frames at twice their size, adding a finer pyramid level with smaller anchors, or detecting on overlapping tiles (SAHI, Akyon et al. 2022).
- Fit the backbone less to the training worlds, with a lower learning rate for the backbone than for the heads or fewer fine-tuned stages, and judge it on held-out worlds, since the frozen backbone's road transferred best.
- Calibrate the detection confidence with temperature scaling before any decision reads it as a probability.
