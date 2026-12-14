# Underwater debris detection with YOLOv6 Nano

How well can a detector distinguish marine debris from plants, animals and underwater equipment? I fine-tuned YOLOv6 Nano on a four-class version of TrashCan and examined where the detector made mistakes.

**First result** — After three epochs, the model reached **35.9% mAP@50** and **24.1% mAP@50–95** on the validation split. Small objects were the hardest to detect.

## Detection Examples

Comparison between ground truth annotations (left)
and YOLOv6 Nano predictions (right) after 3 epochs.

![Detection Results](assets/ground_truth_vs_predictions.png)

*Confidence threshold: 0.25*

## Validation results

| Metric | All sizes | Small | Medium | Large |
| --- | ---: | ---: | ---: | ---: |
| AP averaged over IoU thresholds 0.50–0.95 | 24.1% | 8.1% | 21.0% | 25.2% |

These scores come from the final epoch of the three-epoch run. They cover all four classes. The 8.1% score includes small animals, plants and equipment as well as debris. A separate evaluation is needed to quantify performance on small pieces of trash alone.

## What the model missed

I compared predictions with ground-truth boxes on six validation images. For this visual check, I displayed detections with confidence scores of at least 0.25.

- In one frame, the detector labeled a plant as trash with 51.1% confidence. The predicted box closely followed the annotated plant, so the main error was the class label.
- In a blurry frame, no prediction cleared the display threshold despite an annotated piece of debris.
- In another frame, the detector located a small piece of debris with 67.9% confidence.

These examples motivate two checks. Does the detector often confuse plants with debris? How much does performance change when the same images are blurred?

## Dataset and training

The reduced TrashCan dataset contains 6,008 training images and 1,204 validation images. The table counts annotated objects, so one image can contribute several entries.

| Class | Training boxes | Validation boxes |
| --- | ---: | ---: |
| Animal | 1,750 | 548 |
| Plant | 405 | 102 |
| Remotely operated vehicle (ROV) | 2,653 | 664 |
| Trash | 4,933 | 1,281 |
| **Total** | **9,741** | **2,595** |

The training split contains about 12 times as many trash annotations as plant annotations. This imbalance is one possible explanation for the observed confusion. A single example cannot establish the cause.

I used PyTorch in Google Colab, initialized YOLOv6 Nano from pretrained weights and trained with a batch size of 8 at an input size of 640 × 640. I evaluated the model after each epoch with the COCO bounding-box metrics.

### Class Distribution

![Class Distribution](assets/class_distribution.png)

### Ground Truth Visualization

Sample training images with bounding box annotations
across the four object categories.

![Ground Truth](assets/ground_truth.png)

## Experiments in progress

- **Training duration** — A separate 30-epoch run starts from the same pretrained weights. I will compare final-epoch validation scores across the two runs.
- **Visibility** — The planned evaluation uses one fixed checkpoint on three versions of each validation image. The original, half-brightness and Gaussian-blurred versions share the same annotations. I will report the change in AP in percentage points.

## Credits

I adapted the [LearnOpenCV training notebook](https://github.com/spmallick/learnopencv/tree/master/YOLOv6-Custom-Dataset-Training-Underwater-Trash-Detection) and used the reduced dataset linked in the [tutorial](https://learnopencv.com/yolov6-custom-dataset-training/). The detector and training code come from [Meituan YOLOv6](https://github.com/meituan/YOLOv6).

My work includes the annotation analysis, fine-tuning runs, comparison of predictions with ground truth and design of the visibility experiment.
