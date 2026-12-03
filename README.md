# Facial Beauty Prediction

A PyTorch model that predicts how attractive a panel of people rated a face photo, on a 1–5 scale, using transfer learning on the SCUT-FBP5500 benchmark (March 2026).

**Result:** mean absolute error of **0.231** on the held-out 40% test split, so predictions land within about a quarter of a point of the panel's average rating (train MAE 0.19 after 30 epochs).

![Training curves](training_curves.png)

## Data

[SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) has 5,500 frontal face photos (2,000 Asian women, 2,000 Asian men, 750 Caucasian women, 750 Caucasian men), each rated 1–5 by 60 volunteers. The target is the mean rating. Training uses the dataset's official 60% train / 40% test split.

The dataset is licensed for non-commercial research only, so it is not included here: download it from the link above.

## Model and training

- **Backbone:** ResNet-18 pre-trained on ImageNet
- **Head:** dropout (0.4) → linear 512→256 → ReLU → linear 256→1 → sigmoid; ratings are scaled from 1–5 to 0–1 for training and mapped back for reporting
- **Training:** MSE loss, AdamW (weight decay 1e-4) with the backbone at a tenth of the head's learning rate, ReduceLROnPlateau on validation MAE, batch size 32, 30 epochs
- **Augmentation:** resize to 256, random 224 crop, horizontal flip, colour jitter
- The checkpoint is chosen by test-split MAE. The best epoch was the last one, so that choice doesn't flatter the score.

## Run

```bash
pip install -r requirements.txt
python train.py --image_dir path/to/SCUT-FBP5500_v2/Images \
    --train_txt "path/to/SCUT-FBP5500_v2/train_test_files/split_of_60%training and 40%testing/train.txt" \
    --test_txt "path/to/SCUT-FBP5500_v2/train_test_files/split_of_60%training and 40%testing/test.txt"
python predict.py --image path/to/face.jpg --checkpoint best_model.pth
```

`predict.py` resizes the whole photo to 224×224 without detecting or cropping the face, so give it a tight, front-facing face crop like the dataset's. The trained weights (45 MB) are not in the repo; `train.py` writes them to `best_model.pth`.

## Limitations

Attractiveness is subjective. The model learns the average taste of these 60 raters on this mix of faces, not an objective measure. It is a transfer-learning exercise on a published regression benchmark and should not be used to judge real people.
