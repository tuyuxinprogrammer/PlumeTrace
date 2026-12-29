# Reading a trigger

Consider the [36-frame sample](../examples/NOTICE.md). Frame 5 contains a plausible region. The first trigger comes eight frames later. The trace shows why.

| Frame | Endpoint lengths | Parent indices | Interpretation |
| ---: | --- | --- | --- |
| 5 | 1 | 0 | A path starts. |
| 6 | 2 | 1 | The region overlaps its predecessor. |
| 7 | 1 | 0 | A different region starts from one. |
| 8 | — | — | No region qualifies. |
| 9 | 1 | 0 | The eventual triggering path starts. |
| 10 | 2 | 1 | The path extends. |
| 11 | 3, 3 | 1, 1 | Two regions inherit the same prefix. |
| 12 | 4, 4 | 1, 1 | Both endpoints remain eligible. |
| 13 | 5 | 1 | A trigger opens the first group. |
| 14 | 6, 6 | 1, 1 | The alert stays active. Neither endpoint triggers again. |

Run `python -m plumetrace.inspect_regions examples/plume.avi 13` for each measurement and predicate at frame 13, including rejected components.

## 1. Form a layer of vertices

[Pixel](../src/plumetrace/pixel_features.py) and [grid](../src/plumetrace/grid_features.py) features compare the current frame to a running background and a short history. The working width is 320 pixels. At 25 fps a 3 s background time constant gives an update weight of roughly 0.013 per frame.

A vertex is a pair of branch index and region. Each branch tests three Boolean predicates on that pair. In broad terms, `p` tests motion and extent, `q` checks color, and `r` checks dynamic evidence such as texture change, spread or nearby flicker.

| Mode | Region | Examples of checks |
| ---: | --- | --- |
| 1 | Pixel component | Foreground area, saturation, edge loss and temporal change |
| 2 | White or pale plume | Local activity at most 0.45 for the local rule, grayscale deviation at least 16 for the broad rule |
| 3 | Blue-tinged plume | At least 3 cells, saturation at most 90, warm support and flicker |
| 4 | Dark smoke | Darkening near warm pixels, motion and texture support for broad clouds |

The table highlights individual tests. The [full predicates](../src/plumetrace/smoke_rules.py) use the [configuration](../src/plumetrace/config/model.json), including early support for weak or dark regions. Warm pixels alone cannot trigger a smoke decision.

$$
V_t = \{(i,R) \mid R \in C_{t,i},\ p_i(R) \land q_i(R) \land r_i(R)\}.
$$

Here $C_{t,i}$ is the list of proposed regions in branch $i$. If two regions score `110` and `001`, neither belongs to the layer. Pooling their bits would create evidence that no region supplied.

## 2. Extend overlapping paths

A directed edge connects $u \in V_{t-1}$ to $v \in V_t$ when their original boxes share **positive area**. Touching at an edge or corner does not count. Cross-branch edges are allowed.

$$
L_t(v) = 1 + \max\left(\{0\} \cup \{L_{t-1}(u) \mid u \to v\}\right).
$$

The empty first layer of predecessors makes every first-frame vertex a root. By induction, a path of length greater than one must extend a predecessor, and any longest predecessor can be extended by one. Thus the recurrence stores the longest path ending at each vertex. A new region with no predecessor can start immediately, even when a different path remains active.

[Paths.step](../src/plumetrace/smoke_rules.py) records one maximizing parent, breaking ties by input order. It compares at most $|V_{t-1}|\,|V_t|$ pairs per step. Online linking holds two adjacent layers and a length per endpoint. Saving a complete trace to disk is optional for the algorithm.

## 3. Distinguish decisions from notifications

- **Trigger** if at least one endpoint has length exactly five. Simultaneous triggers produce one frame event. At a merge only the longest prefix survives.
- **State** is the maximum length capped at five, or zero for an empty layer. One uninterrupted chain triggers on its fifth frame and then holds. Other chains may reach five independently.
- **Notify** on a trigger if no previous frame had state five, or if more than 3.33667 s have passed since the last such frame. This temporal grouping can combine independent nearby sources.

The [localization pass](../src/plumetrace/region_graph.py) weighs neighboring cells, favors supported components and trims their bounds. It falls back to the prior box when support is weak. Display boxes never feed back into the path recurrence.

## Trace fields

Each row of `frames/input.csv` corresponds to one decoded frame. Timestamps use the first decoded frame as zero. When a timestamp fails to advance the reader steps by the reciprocal of the reported frame rate.

| Field | Interpretation |
| --- | --- |
| `frame`, `time_s` | One-based frame number and video time in seconds |
| `mode`, `p`, `q`, `r`, `candidate` | The selected region and its decision |
| `raw_boxes` | Space-separated `mode/x/y/width/height` entries in original image coordinates |
| `path_lengths`, `path_parents` | One value per box. Parents index the preceding row from one. Zero denotes a new path. |
| `selected` | One-based displayed endpoint, or zero when none qualifies |
| `prev_*`, `loc_*` | Prior and refined boxes in pixels |
| `state`, `alarm`, `notify`, `episode` | Capped length, raw trigger, notification and group identifier |

[Back to the quickstart](../README.md#quickstart) · [Experiments](../benchmark/README.md)
