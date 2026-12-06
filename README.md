# PPE Compliance Monitoring (AIC-304 CCP, Deliverable 1\)

Detects people, helmets and high-visibility vests in CCTV-style video, tracks each worker, and raises ONE alert per worker per violation when it lasts longer than a set time inside a danger zone.

## Design

- Person detector \+ tracker: COCO YOLO11s (imgsz 960\) \+ BoT-SORT  
- PPE detector: our fine-tuned YOLO11s (classes: person, helmet, no\_helmet, vest, no\_vest)  
- PPE-to-person association: each helmet/vest box goes to ONE person (box centre inside the person box, helmets only in the top 45%; the nearest expected head/chest position wins)  
- Violation logic: temporal smoothing (last 15 frames), grace period 0.7 s, one alert per (track, violation)  
- Why two models: our model finds far, small people poorly on the street clip (0.22 persons/frame vs 2.05 for COCO)

## Data

- Own labelled frames: see data\_local.zip (YOLO format, classes.txt)  
- Public data: Kaggle "Construction Site Safety Image Dataset Roboflow", remapped to our 5 classes  
- Split: train / valid / test as in the merged dataset

## Results (test set, seed 0, Colab T4 GPU, 30 epochs, imgsz 640\)

| Model | mAP50 | mAP50-95 | FPS (T4) |
| :---- | :---- | :---- | :---- |
| YOLO11s | 0.792 | 0.481 | 72.4 |
| RT-DETR-L | 0.868 | 0.543 | 27.3 |

Recall (IoU 0.5), conf 0.10 / 0.25:

- person: YOLO11s 0.834 / 0.785, RT-DETR-L 0.939 / 0.912  
- no\_helmet: YOLO11s 0.646 / 0.646, RT-DETR-L 0.771 / 0.729 Minimum target no\_helmet recall 0.85 is NOT met. Person recall 0.90 is met by RT-DETR-L only.

Pipeline on Colab CPU (per frame): person detect 735 ms, PPE detect 354 ms, track 14 ms, decode 1.2 ms (0.91 FPS).

## Alert settings

Defaults: 3.0 s and violation ratio 0.6. For the short, noisy test clip we used 0.7 s and 0.4 (stated in the report).

## Files

- weights/: trained weights  
- results/: comparison.csv, error\_cases/, final\_run/ (alerts.json, snapshots)  
- notebooks/: the Colab notebook with all code  
- data\_local.zip: our labelled local subset  
- requirements.txt: pinned versions (Python 3.13.18)

RT-DETR-L weights (66 MB): \<\>&nbsp;