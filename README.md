# Rock, Paper, Scissors detection with YOLO26n

**Daniyar Issengaliyev · KBTU · CSCI1409 Deep Learning · Final project, Option B**

Does increasing the input size from 640 to 800 pixels help a detector recognize hand gestures on webcam photos? On 80 photos I collected, mean mAP@0.5 rose from **68.57% to 69.16%**. The 800-pixel model improved on only one of three paired seeds. The gain was small compared with the variation across runs.

[Training notebook](RPS_Final_Colab.ipynb) · [One-cell demo](demo.ipynb) · [Six checkpoints](final_checkpoints/) · [Experiment log](final_results/experiment_log.csv) · [Test set](final_test_set/test/)

## Reproduce the test scores

Run these commands from the repository root. The local demo and metric script ran on macOS with Python 3.14.7. The [pinned packages](requirements.txt) describe that environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python recompute_map.py
```

The last command reads the 80 image names, [manual labels](final_test_set/test/labels/), [saved predictions](test_predictions/) and [validation thresholds](thresholds.json). It runs on CPU without loading any model. For scoring alone, the only external packages needed are NumPy and pandas. Expected output includes 60 objects, 20 negative images and mean mAP50 values of 0.6857 and 0.6916.

## Try a new photo

Open [demo.ipynb](demo.ipynb) in VS Code with the Jupyter extension. Select the Python kernel from `.venv` and run the single cell. It reads [demo.jpg](demo.jpg), draws boxes and prints the class and confidence. Change the source path to try a new image outside the test set.

The [demo weights](models/best.pt) match the 800-pixel checkpoint with seed 0. This run had the highest validation F1 (0.98). Its threshold is 0.435. The sample photo produced Scissors with a score of 0.7799, so raising the threshold to 0.90 would hide that box.

## Data and labeling rules

I used [Rock Paper Scissors v44 on Roboflow](https://universe.roboflow.com/team-roboflow/rock-paper-scissors-detection/dataset/44). I moved eight video frames and their labels into training to keep two known video sources together. The corrected split contained 601 training images, 148 validation images and 76 public test images. I excluded the last 76 from the final evaluation. A SHA-256 check found no identical files across public splits. A visual similarity check flagged 199 candidate pairs, which were not all manually verified.

I took 80 photos with a MacBook webcam in different rooms, lighting conditions and hand positions. I manually drew boxes in Roboflow and committed the [personal test set](final_test_set/) before training (commit `6df6ad1`). All 80 photos stayed in the test split.

| ID | Gesture | Labeling rule | Photos | Example |
|---|---|---|---:|---|
| 0 | Paper | Open hand with extended fingers | 20 | [Photo](final_test_set/test/images/-n-e-17-12-2026-20-22-2_jpg.rf.4340086b4976e8b8654182b932adbea0.jpg) · [Label](final_test_set/test/labels/-n-e-17-12-2026-20-22-2_jpg.rf.4340086b4976e8b8654182b932adbea0.txt) |
| 1 | Rock | Closed fist | 20 | [Photo](final_test_set/test/images/-n-e-17-12-2026-20-20-4_jpg.rf.f95b8534824daaa2c86e4bf222683b0a.jpg) · [Label](final_test_set/test/labels/-n-e-17-12-2026-20-20-4_jpg.rf.f95b8534824daaa2c86e4bf222683b0a.txt) |
| 2 | Scissors | Index and middle fingers extended in a V | 20 | [Photo](final_test_set/test/images/-n-e-17-12-2026-20-20-2_jpg.rf.ea69785abccc99502c3def0fea33661c.jpg) · [Label](final_test_set/test/labels/-n-e-17-12-2026-20-20-2_jpg.rf.ea69785abccc99502c3def0fea33661c.txt) |
| None | Negative | Thumbs-up with no target gesture. Leave the label file empty | 20 | [Photo](final_test_set/test/images/-n-e-17-12-2026-20-18-2_jpg.rf.ae8fa0456a1d37d25dfa9fab81083e7b.jpg) · [Label](final_test_set/test/labels/-n-e-17-12-2026-20-18-2_jpg.rf.ae8fa0456a1d37d25dfa9fab81083e7b.txt) |

Draw a tight box from the wrist to the fingertips, excluding the forearm. Use the visible finger position to distinguish a rotated gesture. If a pose is unclear, review the original before assigning a class. A thumbs-up does not count as a fist. Each YOLO label row stores `class_id center_x center_y width height`, with coordinates normalized by image width and height.

## Training and validation

The [Colab notebook](RPS_Final_Colab.ipynb) contains the original experiment and saved outputs. For review, use the scoring command above. **Run all repeats training and writes test predictions.** Keep the submitted predictions unchanged.

To reproduce training in a separate workspace, use a T4 runtime and run sections 1 and 2. Supply the authorized v44 ZIP with the top-level folder `Rock Paper Scissors/` when prompted. The original setup used Python 3.13.18, PyTorch 2.14.1+cu130 and Ultralytics 8.4.212. Each run started from `yolo26n.pt` and used 25 epochs, a batch size of 16 and automatic optimizer selection. The same seed pairs were used at both sizes. Input size changed during both training and inference.

Section 3 plots the mean training and validation losses across the three seeds. Classification loss fell quickly in the first five epochs. Validation box loss ended near 1.22 for both sizes, while training box loss reached about 1.0. Section 4 shows the validation F1 curves used to choose each confidence threshold.

![Mean training and validation loss for both image sizes](final_results/loss_curves.png)

## Results on the personal test set

Each seed links to its trained weights. The last column gives the mean and sample standard deviation across three seeds, in percentage points.

| Input | Seed 0 mAP50 | Seed 1 mAP50 | Seed 2 mAP50 | Mean precision | Mean recall | mAP50 mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| 640 px | [70.61%](final_checkpoints/imgsz640_seed0.pt) | [69.52%](final_checkpoints/imgsz640_seed1.pt) | [65.60%](final_checkpoints/imgsz640_seed2.pt) | 61.72% | 65.00% | 68.57 ± 2.63 |
| 800 px | [69.24%](final_checkpoints/imgsz800_seed0.pt) | [66.95%](final_checkpoints/imgsz800_seed1.pt) | [71.29%](final_checkpoints/imgsz800_seed2.pt) | 67.51% | 63.89% | 69.16 ± 2.17 |

The 800-pixel runs took 6.24 minutes on average, compared with 4.84 minutes at 640. Mean recall fell by 1.11 percentage points. The extra training time produced no consistent improvement across seeds.

### How the metrics work

I selected each confidence threshold by maximizing validation F1, then kept it fixed for test precision and recall. The script pools true positives, false positives and missed objects across classes. For example, 800 px with seed 0 produced 40 TP, 24 FP and 20 FN. Precision was 40/64 = 62.50% and recall was 40/60 = 66.67%.

For mAP@0.5, I saved predictions down to confidence 0.001. The script ranks boxes by confidence within each class. A match requires an unused reference box of the same class on the same image with IoU of at least 0.50. It averages interpolated precision at 101 recall levels per class, then averages AP over the three classes.

[Per-run metrics](test_results.csv) · [Summary statistics](test_summary.csv) · [Scoring script](recompute_map.py)

## Error analysis

The 800-pixel, seed 0 model made at least one error on 30 images. The [ten reviewed examples](final_results/error_analysis.csv) illustrate four patterns. The suggested causes are visual observations and may overlap.

| Examples | Observed error | Possible explanation |
|---|---|---|
| 1, 3, 4 | Two palms labeled Scissors and one fist labeled Paper | Hand rotation, spread fingers or poor lighting |
| 2, 5, 8 | Missed Rock, Scissors and Paper | Shadow, background clutter or low light |
| 6, 7, 9 | Extra Rock on a sleeve and Scissors on two thumbs-up photos | Confusion with non-target shapes |
| 10 | Correct Paper class but IoU below 0.50 | The predicted box included the forearm |

Green boxes show manual labels. Red boxes show predictions, including correct detections in images with an extra box.

![Ten error examples with reference and predicted boxes](final_results/error_analysis.png)

## Earlier bonus project

The [original notebook](RPS_Detection_Colab.ipynb), `checkpoints/`, `results/` and `camera.py` belong to the earlier 25-versus-35-epoch experiment. Its evaluation used a different test set.
