<h1 align="center">PlumeTrace</h1>
<p align="center"><strong>Interpretable video smoke detection with temporal region graphs</strong></p>
<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/method.md">Method</a> ·
  <a href="benchmark/README.md">Experiments</a> ·
  <a href="examples/NOTICE.md">Sample attribution</a>
</p>

PlumeTrace follows smoke candidates through fixed-camera video. Each trigger comes with a chain of overlapping regions and the measurements that qualified them. Step back through the chain to see why the detector fired, where it lost track, and how the box changed.

The pipeline runs locally on a CPU with Python, NumPy and OpenCV. It needs no model weights or network service.

![PlumeTrace inspecting the first trigger at frame 13, with the smoke box, three passing predicates and a five-frame path](docs/reviewer.png)

*First trigger on the included [FIRESENSE excerpt](examples/NOTICE.md) at 0.480 s. Amber ticks mark individual triggers. Both belong to one notification group.*

## Quickstart

Use Python 3.10–3.13. The reference run used Python 3.10, NumPy 2.2.6 and OpenCV 4.12.0.88.

```sh
git clone https://github.com/tuyuxinprogrammer/PlumeTrace.git
cd PlumeTrace
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the demo from the repository root.

```sh
python -m pip install -c requirements.txt .
plumetrace --input examples/plume.avi --out runs/demo --review
python -m plumetrace.verify_results runs/demo
```

Open **`runs/demo/review.html`** in a browser. Press **←** four times to go from frame 13 back to frame 9, where the triggering path began. Switch to **All candidates** to see the boxes used for linking. The second trigger at frame 27 (1.040 s) is grouped with the first.

| Output under `runs/demo/` | What to inspect |
| --- | --- |
| `review.html` | Offline viewer with up to 120 frames around the first trigger or candidate |
| `frames/input.csv` | All 36 frames, measurements, parent links, boxes and decisions |
| `videos/input.mp4` | Annotated playback with frame numbers and timestamps |
| `summary.csv` and `metrics.json` | Full-clip counts, parameters and runtime |

### Analyze another video

```sh
python -m plumetrace --input camera.mp4 --out runs/camera --review --no-video
```

Use a fresh output directory for each run. `--no-video` skips MP4 encoding while retaining the trace and optional viewer. For MP4 output the writer uses FFmpeg with libx264 when available on PATH, or OpenCV's MPEG-4 writer when FFmpeg is absent. The HTML file embeds video frames. Treat it as a copy of the input when sharing.

## From pixels to a trigger

1. **Measure each region.** Pixel and grid branches test motion, color and texture or spread. All three conditions must hold in the same region.
2. **Link consecutive frames.** Each region inherits the longest overlapping path or starts a new one. A moving object elsewhere cannot block a new path.
3. **Confirm and localize.** A path reaching length five triggers a decision. A separate spatial pass refines the displayed box. Nearby triggers are grouped for review.

See the [recurrence and trace fields](docs/method.md) or [inspect the thresholds](src/plumetrace/config/model.json).

## Recorded results

The test split contains 20 videos and 14,991 frames. The same scenes informed rule revisions, so these are **replay results**. Nine of the eleven positive clips already show smoke at the start.

| Configuration | Smoke clips detected | Negative clips flagged | Mean delay on hits |
| --- | ---: | ---: | ---: |
| Pixel regions only | 7 / 11 | 0 / 9 | 10.698 s |
| Four branches without spatial linking | 11 / 11 | 1 / 9 | 0.430 s |
| **Four branches with per-region paths** | **11 / 11** | **0 / 9** | **0.451 s** |

The median delay was 0.400 s. Mean first-trigger box IoU rose from 49.35% to 58.61% after refinement. On S08 the box covered only 12.27% of the reference region. The [experiment notes](benchmark/README.md) explain the splits, controls and limitations. This research prototype has no validation for life-safety use.

## Verification

```sh
python -m plumetrace.test_logic
python -m unittest discover -s tests -v
python benchmark/audit.py
```

The first two checks exercise temporal rules and the bundled video. The last recalculates the summary from the published CSVs using only the Python standard library. [Full replay](benchmark/README.md#full-replay) requires the source recordings.

## License and data

Original PlumeTrace code is released under the [MIT license](LICENSE). The excerpt and preview use [FIRESENSE](https://doi.org/10.5281/zenodo.836749) by Nikos Grammalidis, Kosmas Dimitropoulos and Enis Cetin under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution and modifications](examples/NOTICE.md). Third-party dependencies retain their own licenses.
