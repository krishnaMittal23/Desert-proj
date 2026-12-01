# Camouflage Detection with a Survey Drone — Desert Edition (Gazebo + ROS 2 + YOLOv8)

A simulated quadcopter takes off from a desert helipad, flies an autonomous **lawnmower search** over a
photo-textured desert and finds **desert-camouflaged soldiers (including a ghillie-suit sniper), a netted jeep,
a camo tent, a camel and a gazelle**. A YOLOv8 model trained on auto-labelled desert images detects them;
detections are **geolocated on the terrain** and **scored against hidden ground truth**.

This is the desert version of the forest project (`../Es-proj`). The ROS 2 nodes, mission logic and training
pipeline are the same; the world, targets, dataset and trained model are new.

---

## The desert world (`scripts/gen_desert.py`)
- **240 m × 240 m** of terrain with **wind-shaped transverse dunes** (gentle windward slope, steep slip face),
  **gravel plains** between dune patches, a **dry riverbed (wadi)**, **flat cracked clay pans**, three
  **sandstone plateaus** with scree and boulders, and a **vehicle track** from the helipad.
- Ground: a 4K texture baked from CC0 **Poly Haven photo textures** (aerial sand, desert gravel, cracked ground,
  dry riverbed, rock faces, track sand) with contact shadows under plants and rocks.
- Vegetation and rocks: **Poly Haven Namaqualand scans**, real desert plants photographed in South Africa:
  quiver trees, searsia and rooibos shrubs, succulents, dead quiver trunks, desert boulders and stones.
  Plus procedural **umbrella acacias** along the wadi and dry grass tufts.
- The raw scans are 50k–600k triangles each, so `desert_assets.load_ph` welds and simplifies them
  (`pyfqmr`) to 0.4k–20k triangles. The whole desert is about **1.5 M vegetation triangles**, roughly a third
  of the forest, so it runs more smoothly.
- Horizon: distant dune swells and mesas. Every `--seed` gives a new layout.

### Targets
| Model | Camouflaged | Class |
|---|---|---|
| `person_desert_stand`, `person_desert_crouch` | yes (desert camo patterns) | person |
| `person_ghillie_desert` (prone sniper, dry-grass ghillie) | yes (strongest) | person |
| `person_plain_stand` (red), `person_plain_prone` (blue) | no (control group) | person |
| `tent_desert` | yes | vehicle/tent |
| `jeep_desert_net` (desert camo + netting) | yes | vehicle/tent |
| `camel`, `gazelle` | no | animal |

## How it works
```
Gazebo (desert.sdf) --ros_gz_bridge--> /camo/camera/image --> detector_node (YOLO | baseline)
   drone + RGB cam + bbox cam                /camo/odom                  |  /camo/detections
        ^                                                                v
        +------------ /camo/cmd_vel <---------------------------- mission_node
                                   (lawnmower search, 4-frame confirm, terrain ray-cast geolocation, scoring)
```
Same mission as the forest version: 28 m above ground, 7 lanes / 14 waypoints, a target is confirmed after
4 consistent detections, its position comes from ray-casting the box onto the terrain height map, and the
report compares confirmed targets with `worlds/targets.json`.

## Results
First model (v1), trained on 1,500 auto-labelled frames from 5 random deserts (seeds 1–5), tested on the
unseen desert (seed 42). Validation: precision 0.93, recall 0.92, mAP50 0.95
(person 0.98, vehicle/tent 0.98, animal 0.89).

| Detector (headless drone mission, seed 42) | Targets found | Camouflaged found | False alarms |
|---|---|---|---|
| YOLOv8n v1 (aerial data only) | 9 / 9 | 5 / 5 | 7 |
| **YOLOv8n v3 (aerial + ground data, current)** | **9 / 9** | **5 / 5** | **6** |
| Classical colour-anomaly baseline | 3 / 9 | 1 / 5 | 22 |

Position errors: under 1.5 m for v1, and under 3.2 m for v3 (7 of 9 under 1.2 m).
The v1 false alarms were mostly single dry-grass tufts, which look like the dry-grass ghillie suit.

Model history (all kept under `runs/`):
- **v1** `camo_yolo_v1`: 1,500 aerial frames from deserts 1–5, mAP50 0.950.
- **v2** `camo_yolo_v2`: v1 fine-tuned with ~800 extra aerial frames from deserts 6–8, half of them "hard negative"
  views of empty ground with grass and shrubs, mAP50 0.963 (aerial validation).
- **v3** `camo_yolo` (used by the demos): v2 fine-tuned with 1,000 ground-level frames from the ground scout,
  mAP50 0.920 on the harder combined aerial + ground validation set.

Ground mode check (scout placed 14 m from a target, facing it), before and after adding ground data:

| Target | v2 (aerial only) | v3 |
|---|---|---|
| Desert-camo soldier | "animal" 0.65 (wrong) | person 0.82 |
| Ghillie sniper | "vehicle/tent" 0.69 (wrong) | person 0.48 |
| Netted jeep | missed (grass boxed as person) | vehicle/tent 0.83 |
| Camel | "person" 0.64 (wrong) | animal 0.88 |

Mission reports are in `results/` (`report_yolo_v1_seed42.json`, `report_yolo_v3_seed42.json`,
`report_baseline_seed42.json`).

## Setup (Windows 11 + WSL2 Ubuntu 24.04)
This project shares the Linux install of the forest project (ROS 2 Jazzy, Gazebo Harmonic, PyTorch, Ultralytics),
but builds into its **own** folders (`~/desert_build`, `~/desert_install`) so the two never clash.
Scripts expect the project at `/mnt/c/ES-proj/Desert-proj`.

```
bash scripts/02_build.sh                     # build the ROS package for this project
python3 scripts/fetch_assets.py 2k           # desert textures + Namaqualand scans + leaf alpha maps (~230 MB)
~/camo_venv/bin/pip install pyfqmr           # mesh simplifier used by the generator
python3 scripts/gen_desert.py --seed 42      # build the world (~1 min; scans are cached after the first run)
bash scripts/03_collect.sh 300 1 2 3 4 5     # auto-labelled training images from 5 random deserts
bash scripts/04_train.sh 60                  # fine-tune YOLOv8n
bash scripts/05_mission_test.sh yolo 42      # headless scored mission on the unseen desert
```
If `.sh` files show `$'\r'` errors, convert line endings: `sed -i 's/\r$//' scripts/*.sh env.sh`.

## Run the demo
```
run_demo.bat                 # YOLO, desert seed 42 (RViz off for speed)
run_demo.bat baseline        # classical colour-anomaly detector
run_demo.bat yolo 7 rviz     # another random desert, with RViz
```

## Ground mode: drive a scout with the keyboard
Double-click **`run_ground.bat`** (or `run_ground.bat baseline`, `run_ground.bat yolo 7`). It opens:
- **Gazebo**, with the chase camera following a desert-tan **ground scout** rover parked beside the helipad;
- the **"Ground Scout Camera"** window: the rover's mast camera (2.4 m high) with live YOLO boxes and a status bar
  (position, speed, heading, number of detections);
- a **"Ground scout controls"** window. Keep it selected and drive:

| Key | Action |
|---|---|
| `i` / `,` | forward / backward |
| `j` / `l` | turn left / right |
| `u` / `o` | forward while turning |
| `k` | stop |
| `q` / `z` | faster / slower |

How it works: `ground_node` takes the keyboard commands (`/ground/cmd_vel_teleop`), limits speed and turn rate,
adds the vertical speed that keeps the rover on the sand (height-map look-ahead, so it rides over dunes) and stops
it at the map edge. A second `detector_node` watches `/ground/camera/image`; whenever a target is detected with
confidence ≥ 0.45 the terminal prints `*** SPOTTED <class> (conf ...)`.

Because the original model only ever saw the desert from the air, ground-level training images were added:
`scripts/03b_collect_ground.sh` spawns the rover in each training desert and teleports it 6–32 m from targets at
ground level, recording its camera plus the true boxes from a hidden bounding-box camera on the rover; the model is
then fine-tuned on aerial + ground images together.

## Credits
- Textures and scanned plants/rocks: [Poly Haven](https://polyhaven.com), **CC0**.
- Detector: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Built with ROS 2 Jazzy and Gazebo Harmonic.
