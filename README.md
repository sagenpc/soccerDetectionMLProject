# Soccer Object Detection: Fine-tuning YOLO11 vs. the SoccerNet Baseline

Detects **players, goalkeepers, referees and the ball** in broadcast soccer video, and measures how much soccer-specific fine-tuning improves on the detector used by the SoccerNet Game State Reconstruction baseline.

![Baseline vs. fine-tuned](results/charts/A_baseline_vs_finetuned.png)

## Results (test set)

<!-- Paste the table printed by cell 12 of notebooks/weeks2-4_train_compare_demo.ipynb (also in results/summary_table.csv) -->

| Model | Person AP@50 (merged) | Ball AP@50 | Referee / GK AP@50 | FPS (T4) |
| --- | --- | --- | --- | --- |
| SoccerNet baseline @ 640 |0.704 |0.099 | not detected |44.8 |
| SoccerNet baseline @ 1280 |0.719 |0.338 | not detected |11.2 |
| Fine-tuned (ours) @ 640 |0.977 |0.377 |0.953/0.925 |43.8 |
| Fine-tuned (ours) @ 1280 |0.979 |0.606 |0.922/0.932 |11.2 |

All rows are scored with the same evaluator (`eval_utils.py`, COCO 101-point AP at IoU 0.5) on the same images. "Person" merges player, goalkeeper and referee so the baseline, which only knows the COCO `person` class, is compared like for like.

## What is compared

| | SoccerNet baseline | Ours |
| --- | --- | --- |
| Weights | `yolo11m.pt` (COCO pretrained) | `yolo11m.pt` fine-tuned on soccer frames |
| Classes | person, sports ball (COCO) | ball, goalkeeper, player, referee |
| Source | TrackLab `configs/modules/bbox_detector/yolo_ultralytics.yaml`, used by [sn-gamestate](https://github.com/SoccerNet/sn-gamestate) | this repo |

The [SoccerNet GSR paper](https://arxiv.org/abs/2404.11335) describes a YOLOv8 detector; the current code loads `yolo11m.pt`, so that is the baseline used here. Starting both models from the same checkpoint means the only difference is soccer training.

## Data

[Roboflow Football Players Detection, version 1](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-2frwp/dataset/1) (CC BY 4.0): 1,072 train, 38 validation and 13 test images of broadcast footage. The test set contains 258 players, 29 referees, 11 goalkeepers and 11 balls.

## Training

1. Fine-tune `yolo11m.pt` at 640 px for up to 50 epochs (early stopping, patience 15).
2. Continue from the 640 model at 1280 px for up to 20 epochs, targeting the small ball.

Final model choice: the 1280 model if it raises ball AP@50 by more than 0.02 and still runs at 15 FPS or more; otherwise the 640 model.

## Reproduce

Both notebooks run on Google Colab with a free T4 GPU. Add your Roboflow API key in Colab Secrets as `ROBOFLOW_API_KEY`.

| Notebook | What it does | Time on T4 |
| --- | --- | --- |
| `notebooks/week1_baseline.ipynb` | Downloads data, scores the baseline, failure screenshots | ~10 min |
| `notebooks/weeks2-4_train_compare_demo.ipynb` | Trains both models, head-to-head comparison, error analysis, charts, demo video | ~2.5 h |

Run the detector on your own footage:

```bash
pip install -r requirements.txt
python infer.py --weights models/soccer_yolo11m_640.pt --source match.mp4
```

Model weights are attached to the GitHub Release (not committed, about 40 MB).

## Repository layout

```
notebooks/        Colab notebooks (week 1 baseline; weeks 2-4 training and evaluation)
eval_utils.py     shared AP@50 evaluator used for every model
test_eval.py      unit tests for the evaluator (python test_eval.py)
infer.py          command-line inference on images or video
results/          tables (CSV), charts (PNG) and example images
```

## Limitations

- The test set is small (13 images, 11 balls), so ball AP in particular moves a lot with a single detection. Validation-set numbers are reported as a second check.
- Train, validation and test frames may come from the same matches, so scores can be optimistic for unseen broadcasts.
- Error causes ("too small", "blurry", "crowded/occluded") come from simple rules (box under 32 × 32 px, Laplacian variance under 50, overlap above 0.1 IoU), checked by eye on a sample.
- Detection only: no tracking, team assignment or pitch mapping.

## Acknowledgements and licenses

Dataset by Roboflow (CC BY 4.0). Demo clip from the [Roboflow sports](https://github.com/roboflow/sports) examples, originally from the DFL Bundesliga Data Shootout competition on Kaggle; the notebook only uses a clip whose match is absent from the training data. Baseline setup from SoccerNet / TrackLab. Models trained with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), so code and weights derived from it fall under AGPL-3.0.
