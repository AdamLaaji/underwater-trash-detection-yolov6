# Underwater debris detection with YOLOv6 Nano

**Adam Laaji** · Computer vision · PyTorch · TrashCan

I fine-tuned YOLOv6 Nano to distinguish underwater debris from animals, plants and remotely operated vehicles (ROVs). The 30-epoch run reached **62.4% mAP@50** and **41.5% mAP@50–95** on validation. Small objects remained the hardest to detect.

[Read the experiment with saved outputs](notebooks/training.ipynb) · [Download epoch metrics](results/epochs.csv) · [Full-size comparison](assets/detections_3_vs_30.png)

## Six validation frames, two training runs

Each row shows the reference annotations, then predictions after 3 and 30 epochs. Both prediction columns use a confidence threshold of 0.25 for display.

![Ground truth, 3 epochs and 30 epochs on the same six frames](assets/detections_3_vs_30.png)

- **Row 1 — Class correction.** The baseline labeled a plant as trash (51.1%). The longer run detected the plant (70.2%) but also produced overlapping boxes.
- **Row 2 — Higher confidence.** The score for the same piece of debris rose from 38.4% to 91.5%. The extra animal prediction disappeared.
- **Rows 4 and 5 — Missed debris.** Neither run detected the annotated debris in row 4 at this threshold. In row 5 the longer run produced fewer extra boxes but still missed the small object on the left.

These examples illustrate individual errors. The table below reports performance on all 1,149 validation images across the four classes.

## What changed with longer training?

![Validation AP by run and object size](assets/comparison.png)

| Final epoch | mAP@50 | mAP@50–95 | AP@75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 35.9% | 24.1% | 26.1% | 8.1% | 21.0% | 25.2% |
| 30 | **62.4%** | **41.5%** | **43.6%** | **12.0%** | **33.9%** | **49.5%** |

The largest gain was on large objects (+24.3 points), compared with +3.9 points on small objects. Size groups use COCO AP across IoU thresholds 0.50–0.95. All scores cover four classes. They do not measure debris alone.

![Validation scores and training losses over 30 epochs](assets/learning.png)

The two runs started independently from pretrained weights. Epoch 3 of the longer run reached 25.6% mAP@50–95, compared with 24.1% at the end of the short run. The training schedules depend on the planned duration. This comparison describes two runs, with no estimate of run-to-run variance.

The longer run peaked at 62.7% AP50 in epoch 29 and 41.5% averaged AP in epoch 30. Both prediction files cover the same 1,149 validation image IDs. No held-out test results are reported.

## Data and method

Both logs report **5,678 training images and 1,149 validation images**. The initial directory listing counted 6,008 and 1,204 entries before loader checks. The chart below counts annotated objects in label files. Trash annotations outnumber plant annotations by approximately 12 to 1 in the training folder.

![Annotated object counts](assets/class_distribution.png)

[Inspect training annotations](assets/ground_truth.png)

I used a Tesla T4 in Colab, PyTorch 2.14.1+cu130, the YOLOv6n fine-tuning configuration, 640 × 640 inputs, batches of eight and validation after every epoch. Training took approximately 12 and 102 minutes respectively.

## Explore or reproduce

- **Read** the [training notebook](notebooks/training.ipynb) directly on GitHub. Its saved figures require no GPU.
- **Rebuild the plots** from the project root with `python -m pip install -r requirements.txt` followed by `python src/report.py`. To re-extract metrics, pass the path to the unpacked results archive as an argument. The parser targets these two YOLOv6 logs.
- **Repeat training** in a fresh GPU Colab runtime using the optional cells in the notebook. Set `RUNS = [3, 30]` to enable training. The original YOLOv6 commit was not recorded, so upstream dependencies can change.
- **Try inference** with [inference.ipynb](notebooks/inference.ipynb) and a trusted four-class checkpoint. Weights are separate from this repository.

## Credits

The [LearnOpenCV tutorial](https://learnopencv.com/yolov6-custom-dataset-training/) and [reference notebook](https://github.com/spmallick/learnopencv/tree/master/YOLOv6-Custom-Dataset-Training-Underwater-Trash-Detection) supplied the reduced TrashCan dataset link and training recipe. The detector comes from [Meituan YOLOv6](https://github.com/meituan/YOLOv6). Underwater frames retain their source attribution to JAMSTEC.

My work covers the annotation audit, the two training runs, the comparison of validation scores by object size and the review of detection errors.
