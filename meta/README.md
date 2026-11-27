# meta

Metadata and reference results for reproducing OCTA-SOT.

## AntiUAV300/

Split files for Anti-UAV300, derived from the original [ZhaoJ9014/Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV) dataset. Preprocessing: resize frames to 960×540, convert videos to images, and split into train/val/test. No other preprocessing is applied.

Each line is formatted as:

```
<sequence_name>\t<fragment_id>\t<start_frame>\t<end_frame>
```

- `train_list.txt` — training split (199 entries)
- `val_list.txt` — validation split (79 entries)
- `test_list.txt` — test split (139 entries)

## method/OCTA/

- `overview.png` — OCTA-SOT method overview: single-modal tracking process and online joint adjustment process (calibrate, update, adaptive adjustment).
- `Challenges.png` — main challenges in RGBT anti-UAV tracking: time/space misalignment, viewpoint differences, and content differences.

## result/OCTA-SOTV1/

Tracking results of OCTA-SOT (V1) on the Anti-UAV300 **test** split (139 sequences):

- `infrared/*.txt` — infrared bounding boxes (x, y, w, h, tab-separated)
- `visible/*.txt` — visible bounding boxes
- `*_time.txt` — per-frame runtime (seconds)
- `*_object_presence_scores.txt` — object presence scores
