# Data and evaluation

## FAR26 dataset

`configs/scenes/far26.yaml` defines 20 large-scale UE5.8 outdoor scenes, independent of
the MACARONS++ set: `factory`, `factory_exterior`, `industrial_city`, `industrial_harbour`,
`liberty_island`, `military_airport`, `newyork_city`, `residential_houses`,
`nimikko_japanesecity`, `old_factory`, `modular_european_town`, `rome`,
`modern_city_environment`, `modern_hospital_leartes`, `modular_neighborhood_pack`,
`madrid_street`, `suburbs_citypack`, `miami_beach`, `seaside_town`, `trainstation`.

- **GT**: `benchmark_gt/far26/<scene>_gt_official.npz`, 100k points sampled area-weighted
  on the UE render meshes (StaticMesh + ISM instances, Landscape included via OBJ export
  or a raycast heightfield fallback). `seaside_town` excludes the water plane: its GT
  keeps 61,172 valid points and stores the 38,828 excluded points in `removed`; the
  other 30 scenes in the repository keep 100,000 points each. `visibility_ratio = 1.0`
  is stored on purpose: coverage is reported raw with no visibility correction.
- **Starts**: r1 = PlayerStart column at `min(box top + 15 m, box bottom + 0.7 * RANGE)`
  (`seaside_town` and `trainstation` use a fixed 60 m); r2-r5 = box corners inset 15% of
  the half-extent from each edge (7.5% of the span) at box top + 15 m (a fixed 60 m for
  `seaside_town` and `trainstation`). Pass `--start 1..5`.
- **Parameters**: derived from each task box by `scripts/far_params.py`, with the global
  caps that keep large-scene scale-law values inside the 130 m sensor range
  (`DINVR <= 0.8 * RANGE`, viewpoint ring radius and height offset `<= 0.5 * RANGE`).
- **Packages**: the 20 UE scene packages are distributed separately from this repository.
- **Batch runs**: see [`usage.md`](usage.md#host-side-scene-launchers) for
  `run_scene_pkg.sh` / `run_far26_batch.sh` examples.

### Ground-truth NPZ schema

All `benchmark_gt/**/*_gt_official.npz` files are readable with
`numpy.load(..., allow_pickle=False)` and carry:

| Key | Type / shape | Meaning |
|---|---|---|
| `points` | float32 (Macarons++), float64 (FAR26); `(N, 3)` | GT surface points in ENU metres. Origin is the simulator `PlayerStart`; axes x=East, y=North, z=Up. `N=100000`, except `seaside_town` `N=61172`. |
| `removed` | same dtype as `points`; `(M, 3)` | Points excluded from the GT set (ENU metres). `seaside_town` stores its 38,828 excluded water-plane points; the other scenes store `(0, 3)`. Kept for auditability; never scored. |
| `visibility_ratio` | float64 scalar | Official share of the scene surface visible from anywhere inside `eval_bbox_enu`; used only by `eval_coverage.py` (`min(100, raw / visibility_ratio)`). |
| `eval_bbox_enu` | float64 `(6,)` | Official evaluation box `[xmin, ymin, zmin, xmax, ymax, zmax]` in ENU metres. |
| `A`, `t` | float64 `(3, 3)`, `(3,)` | Transform from the upstream scene source coordinates to ENU metres: `p_enu = A @ p_source + t`. For Macarons++ these record the per-scene similarity/axis permutation and scale; for FAR26 `A = I`, `t = 0` because `points` are already in ENU metres. |
| `scene`, `frame` | string scalar | Scene name matching `configs/scenes/*.yaml`, and frame label `ENU`. |

FAR26 sidecars `<scene>_gt_official_meta.json` add sampling bookkeeping (`points`,
`bbox_enu`, `ps_ue_cm`, `surface_area_m2`, `z_range`, `n_unique_meshes`, `n_instances`).
`seconds` is the wall-clock time spent generating that GT file (not used downstream);
`excluded_water_plane` on `seaside_town` records the removed mesh/actor, point count,
height and half-extent. The point sets are shipped as sampled; do not resample them.

## Evaluation

Every run writes what is needed to score it, so scoring needs neither the simulator nor
the model: `$DUMPDIR/<run>_cloud.npz` (accumulated reconstruction cloud, ENU metres) and
`$DUMPDIR/<run>_traj.npz` (viewpoint poses, `total_path_m`). `scripts/eval_coverage.py`
turns them into the benchmark numbers:

```bash
python3 scripts/eval_coverage.py --scene colosseum --run run1     # --dumpdir defaults to $DUMPDIR
python3 scripts/eval_coverage.py --batch /path/to/delivery        # flat or one-level per-run subdirectories

# FAR26 scenes resolve from the same scene file as the runs
FAR_SCENES=configs/scenes/far26.yaml python3 scripts/eval_coverage.py --scene newyork_city --run run1
```

`--batch` reads `*_cloud.npz` at the top level and one subdirectory down (the
`runs/<iter>/<iter>_cloud.npz` layout written by `run_scene_pkg.sh`), deduplicating files
by real path/inode. Scene names must occur as whole tokens (`rome` does not match
`chrome`); `factory` / `old_factory` / `factory_exterior` are resolved by longest match.
An unknown or ambiguous scene is reported on stderr and makes the batch exit nonzero.

Each `run_scene_pkg.sh` invocation writes `<iter>.meta.json` with the scene, effective
`depth_source`, `precapture`, start pose, status and timestamps. In `--batch` mode,
`eval_coverage.py` groups successful runs by mode (`gt_smoke`, `full_far`,
`vggt_no_precapture`) and only prints a mean within one mode; runs without metadata are
listed separately as `unknown` and never averaged, and failed runs are excluded from means.

Coverage is the official `min(100, raw / visibility_ratio)`: `raw` is the share of GT
surface points that have a reconstructed point within `--eps` metres (default 1.0), and
`visibility_ratio` ships in the GT npz as the share of the scene visible from anywhere
inside the official box. Reporting the raw fraction against published tables
under-reports by construction. For FAR26 `visibility_ratio = 1.0`, so the official score
equals `raw`. Path length is `total_path_m` (take-off leg plus the legs between
viewpoints); the viewpoint count is the number of poses.

The per-step metrics CSV written during the run carries only a progress proxy (GT surface
voxels recorded from enough distinct views, at the map resolution); it is not the score.
