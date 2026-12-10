# CARLA Object Detection Dataset Tools

Code and collection notes for a master's thesis project on efficient traffic object detection
with YOLOv8n. The project uses the CARLA 0.9.16 driving simulator to generate YOLO-format
annotations and to study class coverage for cars, pedestrians, motorcycles, bicycles, traffic
lights, traffic signs, trucks and buses.

> **Status: in progress.** The data collection and labelling tools are in place; model training
> and evaluation have not yet been completed.

## Current progress

- CARLA client and simulator setup confirmed on Windows.
- Data collection, actor inspection, annotation validation and label visualization scripts are
  available here.
- The latest balanced collection run reported 90 images and 1,056 boxes, including all eight
  target classes. These figures are from the collection report and still require manual
  annotation quality review.
- Dataset files and rendered visualizations are intentionally excluded from this repository.
  Keep the dataset separately and do not commit generated images or labels.
- Model training, controlled baseline/balanced comparison, and statistical evaluation have not
  yet been completed.

## Requirements

- Windows and Python 3.12 (the current development environment)
- CARLA 0.9.16 server and its matching Python API available to the active Python interpreter
- Python packages listed in [`requirements.txt`](requirements.txt)

## Run it

Install the Python packages:

```powershell
python -m pip install -r requirements.txt
```

Start CARLA 0.9.16 with Town10HD_Opt available, then from this directory run:

```powershell
python test_carla.py
python collect_balanced_data.py
```

The balanced collector saves beneath `carla_dataset/balanced_dataset/`. Read its configuration
at the top of the script before changing capture settings. The other collection scripts are
earlier utilities; review their path and configuration constants before running them.

### Dataset utilities

```powershell
python validate_labels.py
python visualize_labels.py
python visualize_labels.py --all
```

The visualizer writes rendered images under `carla_dataset/balanced_dataset/visualized/`. The
validator currently targets the original `labeled_dataset` directory; check its constants if you
want to validate a different dataset folder.

## Dataset format

Images and labels are paired by filename. Each YOLO label row is:

```text
class_id x_center y_center width height
```

Coordinates are normalized to image width and height. Class order is defined in the collector
and recorded in `classes.txt` alongside locally collected data. Preserve the same class order
across collection and training. The balanced collector uses:

| ID | Class |
|---|---|
| 0 | car |
| 1 | pedestrian |
| 2 | motorcycle |
| 3 | bicycle |
| 4 | traffic_light |
| 5 | traffic_sign |
| 6 | truck |
| 7 | bus |

## Research caveats

- The CARLA labels are generated automatically. A valid YOLO row does not guarantee that the
  box is visible, correctly classified, or semantically appropriate.
- Static map bounding boxes can include sign-like advertising surfaces, and projected actor
  boxes may include occluded objects. Inspect overlays and correct or filter labels before
  using them for experiments.
- Split data by collection run or scene where practical to reduce near-duplicate train/test
  leakage.
- Simulated results should be reported as CARLA results and not assumed to establish real-road
  performance.

## Repository contents

| File | Purpose |
|---|---|
| `collect_balanced_data.py` | Targeted balanced collection, including rare vehicle views and map sign annotations |
| `collect_labeled_data.py`, `collect_driving_data.py`, `capture_images.py` | Earlier collection experiments |
| `inspect_carla_actors.py`, `inspect_dataset.py` | Actor and dataset inspection |
| `validate_labels.py`, `visualize_labels.py` | Annotation checks and overlay rendering |
| `spawn_vehicle.py`, `test_carla.py` | Basic CARLA connectivity and actor smoke checks |

## License

[MIT License](LICENSE).
