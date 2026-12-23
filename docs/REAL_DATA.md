# Real data in this project (short version)

![overview](figures/fig13_real_data_to_device.png)

## What is real and what is synthetic

| Part | Source | Real? |
|---|---|---|
| Scene photos (labelled, for testing the vision stack) | Places365 validation set, MIT CSAIL (open, research/education use) | **real** |
| Your reference photos (Venice) | `data/input_image_reference/` | **real** |
| VLM + detector weights | local SmolVLM-256M and YOLOX-tiny ONNX (`vlm.models_dir`) | **real** |
| Users, bookings, prices, activities | generator in `travel_reco/data/generator.py` | synthetic |

No open dataset has user history **and** destinations **and** prices **and** photos **and** free-text budgets, so the
behavioural half stays synthetic. Say so in an interview: it is the honest answer and shows you know the gap.

## Keep it light (inference only)

Real photos are used for **inference** (look at a photo, produce a vibe), never for training. The download is a
~55 MB HTTP range of one validation archive, not the whole dataset.

```
python -m travel_reco.cli fetch-real-sample --max-mb 55 --per-theme 40   # 320 labelled photos
python -m travel_reco.cli real-benchmark --per-theme 20                   # 160 photos, ~5 min on CPU
python -m travel_reco.cli build-real-catalogue                            # one real photo per destination
TRAVEL_RECO_IMAGE_SOURCE=real python -m travel_reco.cli demo              # catalogue seen through the real VLM
```

Disk is short? Set `TRAVEL_RECO_REAL_DIR=C:\some\folder` and the sample is stored there instead of `data/real/`.
Models are local only: `vlm.allow_huggingface: false` (default) never contacts huggingface.co.

## Result: does the on-device stack recognise travel themes on real photos?

160 photos, 8 themes, chance = 12.5 %. Label = hand-made Places365 category -> theme map, so labels are noisy.

| Version | Theme accuracy | Note |
|---|---|---|
| v1: one-word VLM answer + text-query lexicon | 16 % | collapsed to "culture" for almost every photo |
| v2: caption + visual lexicon, one-word vote down-weighted | **39 %** fused, 42 % VLM only | ~3x chance |

![confusion](figures/fig14_real_photo_confusion.png)

How to read it:
- **Nature 70 %, culture 75 %, food 45 %** work; **beach, shopping, adventure** are weak (a 256M model's captions are generic).
- The residual error is mostly "predict culture". A bias like this is what a confusion matrix is for.
- The COCO detector slightly *hurts* on scene photos (fused 39 % < VLM 42 %): COCO has objects, not scenes.
  Fix options: lower `detector_weight`, or a scene classifier (Places365 ResNet) as a third signal.
- The lexicon was written after reading ~10 sample captions, so 39 % is mildly optimistic. A clean number needs a
  held-out split and an unseen label source.

## What changed when the catalogue got real photos

`outputs/demo_transcript_real_catalogue.md` vs `outputs/demo_transcript.md` (same questions, same weights):
the `vision` column is no longer a flat 0.9 for everything (the mock analyzer was too generous) and varies with
what the VLM actually sees. Beach destinations now score low on `vision` (0.18) because beach recall is only 20 %.
That is the honest picture of a 256M VLM on real photos.

## Next steps (not done)

1. Real interactions: Gowalla check-ins mapped to the 42 destinations by nearest distance -> a real next-destination test.
2. Scene classifier head (Places365) to fix beach/shopping/adventure.
3. nuScenes (gated, non-commercial) for the severity-router demo on the board path, not for travel.
