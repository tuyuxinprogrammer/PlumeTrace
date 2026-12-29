# Experiments and reproduction

The reported run processed **49 unique videos, 39,614 decoded frames**. Each recording belongs to one split. The split is fixed in the [manifest](../src/plumetrace/config/videos.csv) with SHA-256 digests, one-based onset frames and scene descriptions.

| Split | Clips | Role |
| --- | ---: | --- |
| Development | 23 | Threshold search, localization tuning and interference checks |
| Test | 20 | 11 smoke clips, 3 clear scenes and 6 interference scenes |
| Review | 6 | Uncertain smoke labels, excluded from hit rates and delay estimates |

Some failures on the test scenes guided rule changes. The results quantify behavior on these recordings. A generalization study would need new cameras and independent onset annotations.

## What changed the delay?

A hit requires a trigger at or after the annotated onset. Delay is the video timestamp of the first such trigger minus the onset timestamp. A negative clip with any trigger counts as one false positive. Early triggers on smoke clips are counted separately in `false_events`. No early or false triggers occurred on the final test replay.

| Feature set | Path update | Test hits | Mean delay |
| --- | --- | ---: | ---: |
| Standard | Global round | 11 / 11 | 4.530 s |
| Standard | Per endpoint | 11 / 11 | 4.518 s |
| Enhanced | Global round | 11 / 11 | 0.463 s |
| Enhanced | Per endpoint | 11 / 11 | 0.451 s |

The standard control removes candidates tagged as early support. A global round allows new roots only after all active endpoints disappear. Comparing rows with the same path update shows that the extra early candidates account for most of the reduction. Independent roots save another 0.012 s on average with enhanced features.

Nine positive videos already show smoke in frame one. Their delay measures time since the video began. On P06, smoke becomes visible at 0.70 s and the trigger occurs at 1.10 s, giving 0.40 s. Across eleven hits, acquisition averaged 0.204 s and confirmation 0.247 s.

**Why link regions?** Without an overlap requirement, B02 produces a false trigger at frame 1125. With only the pixel branch, four smoke clips are missed. The full run recorded 212 trigger frames and 27 notification groups across the test set. S04 alone has 49 triggers in four groups. A group is a time-based summary and may contain multiple sources.

## Where are the boxes accurate?

For each positive test clip, one reference rectangle marks the first correct trigger and another marks the middle element of the ordered list of frames with state five. The comparison uses the same frames for both box estimates. Each column averages 11 measurements.

| Frame selection | Prior IoU | Refined IoU | Prior spill | Refined spill |
| --- | ---: | ---: | ---: | ---: |
| First correct trigger | 49.35% | 58.61% | 20.16% | 19.09% |
| Middle active frame | 56.75% | 58.72% | 16.10% | 18.65% |

For prediction $B$ and reference $G$, IoU is $|B\cap G|/|B\cup G|$. Spill is the fraction of $B$ outside $G$. Coverage is the fraction of $G$ inside $B$. S08 has zero spill at first trigger yet covers just 12.27% of its reference. Diffuse plumes can include background inside a rectangular box, especially as the plume expands. These sparse box annotations do not measure pixel segmentation accuracy.

## Inspect the evidence

Run `python benchmark/audit.py` from the repository root. This checks the figures against the saved tables without requiring any video files.

| Files | Contents |
| --- | --- |
| [videos.csv](videos.csv) · [latency.csv](latency.csv) | Per-video outcomes and timing of successful paths |
| [comparison.csv](comparison.csv) · [ablation.csv](ablation.csv) | Per-video controls and all 16 branch subsets with and without linking |
| [path_controls.csv](path_controls.csv) | Two feature sets crossed with two path updates |
| [episodes.csv](episodes.csv) | Group boundaries and raw trigger counts |
| [localization.csv](localization.csv) · [middle.csv](middle.csv) | Paired prior and refined boxes scored at two times |
| [support_grid.csv](support_grid.csv) | Development sweep of the minimum early support count |

In `ablation.csv` the branch mask sums pixel (1), white (2), blue (4) and dark (8). The deployed configuration uses `linked=1` and `mask=15`. Historical baseline values are used for post-run checks only.

## Full replay

The bundled excerpt suffices for the [quickstart](../README.md#quickstart). Full inference requires all originals. Only the excerpt is redistributed.

1. Obtain `smoke_videos.1407.zip` from [FIRESENSE](https://zenodo.org/records/836749). Run `python -m plumetrace.prepare_dataset smoke_videos.1407.zip` to extract the 22 matching `smoke` entries into `data/smoke/`.
2. Supply the remaining 27 `local` entries under `data/fire/` with the relative names in the manifest. If you have a matching ZIP, the same extraction command accepts it. This release verifies those recordings by digest and does not establish an independent download source for them.
3. Run the following from the repository root. The reader checks every input digest before processing its clip.

```sh
plumetrace --split all --jobs 4 --out runs/batch --no-video
python -m plumetrace.verify_results runs/batch
python -m plumetrace.analyze_latency runs/batch
python -m plumetrace.compare_models runs/batch
python -m plumetrace.evaluate_results runs/batch
```

The batch produces full frame traces, `summary.csv` and `metrics.json`. The published `videos.csv` retains the comparable summary columns and omits machine-dependent timings. For the separate development sweep run `python -m plumetrace.tune_thresholds --jobs 4`. Codec and timestamp handling can differ between OpenCV builds.

[Method and trace format](../docs/method.md) · [Media attribution](../examples/NOTICE.md)
