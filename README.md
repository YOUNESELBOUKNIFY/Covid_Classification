# COVID-19 classification from CT and chest X-ray images

PyTorch code to classify medical images as *Healthy* or *Disease*, on two imaging modalities: CT scans and chest X-rays.

## Models

All four models are trained from scratch, with the same classification head, so that they can be compared fairly.

| Name | Model |
|---|---|
| `cnn` | Small convolutional network (4 convolution layers) |
| `vgg16_scratch` | VGG16 with random initialisation |
| `vit1` | Small Vision Transformer, 1 block, written from scratch |
| `vit2` | Same Vision Transformer, 2 blocks |

## Method

- Images resized to 224 x 224.
- Augmentation on the training set: horizontal flip, rotation up to 10 degrees, light colour changes.
- Split by class: 80% training, 10% validation, 10% test.
- AdamW optimiser with a cosine schedule. The model with the lowest validation loss is kept.
- Metrics: accuracy, precision, recall, F1-score and confusion matrix.

## Data

```
data/Covid/
├── CT Scan/
│   ├── Healthy/
│   └── Disease/
└── X-ray/
    ├── Healthy/
    └── Disease/
```

## Run

```bash
pip install -r requirements.txt

python main.py --action train_all --modality ct --epochs 10
python main.py --action eval_all --modality ct
python main.py --action predict --modality ct --model vit2 --image_path image.png
```

Use `--modality xray` for chest X-rays.

## Limits

- The split is made by image, not by patient. Images of the same patient could be in both training and test sets.
- This is a study project. It must not be used for medical diagnosis.

## Author

Younes Elbouknify, personal project.
