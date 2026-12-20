# Visio-Hybrid

A hybrid **CNN + Transformer** image classifier, implemented in both **PyTorch** and **TensorFlow/Keras** with the same architecture, config and workflow.

```
image -> CNN feature extractor -> token bridge (flatten + CLS + positional embedding)
      -> transformer encoder blocks -> CLS token -> classifier
```

- **CNN**: 4 Conv-BN-ReLU stages that turn the image into a small feature map.
- **Bridge**: each spatial position of the feature map becomes a token, then a learned CLS token and learned positional embeddings are added.
- **Transformer**: pre-norm encoder blocks, with classification from the CLS token.

---

## Project structure

```
Visio-Hybrid/
├── configs/
│   ├── pytorch/
│   │   └── config.yaml  # model size, lr, batch size, image size
│   └── tensorflow/
│       └── config.yaml  # model size, lr, batch size, image size
│
├── data/                        # gitignored: one sub-folder per class
│
├── src/
│   ├── __init__.py
│   ├── pytorch/
│   │   ├── __init__.py
│   │   ├── dataset.py           # loading data and transforms
│   │   ├── cnn.py               # CNN feature extractor
│   │   ├── bridge.py            # CNN maps -> tokens + positional encoding
│   │   ├── transformer.py       # attention blocks + output head
│   │   ├── model.py             # CNN + bridge + transformer
│   │   ├── train.py             # training loop, saves best weights
│   │   └── eval.py              # metrics, confusion matrix
│   └── tensorflow/
│       ├── __init__.py
│       ├── dataset.py
│       ├── cnn.py
│       ├── bridge.py
│       ├── transformer.py
│       ├── model.py
│       ├── train.py
│       └── eval.py
├── scripts/
│   ├── __init__.py
│   ├── pytorch/
│   │   └── infer.py         # predict one image (PyTorch)
│   └── tensorflow/
│        └── infer.py        # predict one image (TensorFlow)
├── checkpoints/                 # gitignored: saved weights
├── outputs/                     # gitignored: logs, curves, confusion matrices
├── .gitignore
├── requirements-pytorch.txt
├── requirements-tensorflow.txt
└── README.md
```

---

## Setup

Use a separate virtual environment per framework so their dependencies don't clash.

**PyTorch** & **TensorFlow**

```bash
python -m venv venv-pt
venv-pt\Scripts\activate            # Windows
# source venv-pt/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

> Native Windows TensorFlow (2.11 and later) runs on CPU only. For GPU training use WSL2 or Linux, or use the PyTorch version.

---

## Dataset layout

Put images in `data/`, with **one sub-folder per class**. The folder names become the class names.

```
data/
├── melanoma/
│   ├── img001.jpg
│   └── ...
├── nevus/
└── ...
```

Then set these in `configs/pytorch/config.yaml` or `configs/tensorflow/config.yaml`:

- `data.root`: path to the data folder
- `model.num_classes`: **must equal the number of class folders** (e.g. 9 for a 9-class skin-lesion dataset)
- `data.image_size`: 96 or larger is recommended for detailed images (e.g. dermoscopy). 50 discards most detail.

---

## Run

**Always run from the project root** using `python -m`. Do not run files from inside `src/pytorch/` or `src/tensorflow/` directly, because a folder named `tensorflow` can shadow the real `tensorflow` package.

### PyTorch

```bash
# train (saves checkpoints/best.pt, plots and report in outputs/)
python -m src.pytorch.train --config configs/pytorch/config.yaml

# evaluate the best checkpoint on the validation split
python -m src.pytorch.eval --checkpoint checkpoints/best.pt

# predict one image
python scripts/infer_pytorch.py --image path/to/image.jpg
```

### TensorFlow

```bash
# train (saves checkpoints/best.weights.h5 and checkpoints/classes.json)
python -m src.tensorflow.train --config configs/tensorflow/config.yaml

# evaluate the best weights on the validation split
python -m src.tensorflow.eval --config configs/tensorflow/config.yaml --weights checkpoints/best.weights.h5

# predict one image
python scripts/infer_tensorflow.py --image path/to/image.jpg
```

> Both frameworks write to `checkpoints/` and `outputs/` by default. To keep their results apart, copy the config (e.g. `configs/pytorch.yaml`, `configs/tensorflow.yaml`) and change `paths.checkpoints` and `paths.outputs` in each. Then pass `--config` to the train command (and to the TensorFlow eval command, which also takes `--config`).

---

## Quick smoke test

Run this before a full training run to confirm the pipeline works.

1. In `configs/*/config.yaml`, set `epochs: 2` plus one of:
   - PyTorch: `data.max_samples: 2000`
   - TensorFlow: `train.debug_batches: 20`
2. Run the train command for your framework.
3. It should finish without errors and print a classification report where the classes have different support counts.

---

## Configuration (`configs/*/config.yaml`)

| Key                                                       | Meaning                                                        |
| --------------------------------------------------------- | -------------------------------------------------------------- |
| `data.root`                                               | dataset folder (one sub-folder per class)                      |
| `data.image_size`                                         | images are resized to `size x size`                            |
| `data.val_split`                                          | fraction held out for validation (never augmented)             |
| `data.seed`                                               | random seed for splits and training                            |
| `model.cnn_channels`                                      | channels of the 4 conv stages (exactly 4 values)               |
| `model.embed_dim` / `num_heads` / `ff_dim` / `num_blocks` | transformer size. `embed_dim` must be divisible by `num_heads` |
| `model.num_classes`                                       | number of output classes                                       |
| `train.batch_size` / `lr` / `epochs` / `weight_decay`     | optimisation settings                                          |
| `train.patience`                                          | early-stopping patience                                        |
| `train.use_class_weights`                                 | re-weight the loss for imbalanced classes                      |

The number of tokens is `(image_size / 8)^2`, so 96 gives about 11x11 = 121 tokens. It is computed automatically.

---

## How results are judged

- **Best epoch** is picked on validation **macro-F1** (not accuracy), so a model that ignores rare classes cannot win.
- Reports show **per-class precision, recall and F1**, a confusion matrix, and ROC-AUC for binary tasks.
- The report warns if the model **never predicts** some class.
- Validation data is **never augmented**.

---

## Tips

- **Small dataset (a few thousand images)?** A transformer from scratch is data-hungry. Replace the CNN with a pretrained backbone (ResNet or EfficientNet, ImageNet weights) in `cnn.py`. This is usually the biggest single improvement.
- **Val accuracy far below training accuracy, or below chance?** This is usually a BatchNorm issue (too few steps per epoch, so running statistics haven't settled). Use a smaller batch size so there are more steps per epoch, or lower the BN momentum (already 0.9 in the TF code).
- **Patient or lesion IDs available?** Split by patient, not by image, to avoid train/validation leakage that inflates scores.
- Judge runs by **macro-F1 and per-class recall**, especially with imbalanced classes.

---

## License

MIT License

Copyright (c) 2026 Swanand Kulkarni

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
