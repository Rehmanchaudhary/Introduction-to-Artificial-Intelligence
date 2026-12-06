# Lab 8 — Image Classification with a Convolutional Neural Network (MNIST)

## What this lab is

`Lab_08_Image_Classification.ipynb` trains a **real CNN** in TensorFlow/Keras on **MNIST** — 70,000 handwritten-digit images (28×28 grayscale, digits 0–9) — and evaluates it on the unseen test set.

Architecture (same small-CNN shape as the reference implementation, written from scratch here):

```
Input 28×28×1
  → Conv2D 32 filters, 3×3, ReLU → MaxPool 2×2
  → Conv2D 64 filters, 3×3, ReLU → MaxPool 2×2
  → Flatten → Dense 128, ReLU → Dropout 0.3 → Dense 10, Softmax
```

This replaces the v1 notebook, which trained a plain scikit-learn MLP on the much smaller `load_digits` set (1,797 images, test accuracy 0.975). A CNN shares its filters across the image, so it learns local patterns (edges, curves, loops) once instead of re-learning them at every position — that is the upgrade, and the reason Lab 7's hand-worked convolution matters.

## Results (executed 2026-12-06, CPU, TensorFlow 2.19.0)

- Data: MNIST via `keras.datasets.mnist` (60,000 train / 10,000 test; 10% of train held out as validation)
- Training: 5 epochs, batch 128, Adam — **74.2 seconds**
- Train accuracy: **0.9886** · Validation accuracy: **0.989**
- **Test accuracy: 0.9888 (9,888/10,000 correct)**
- Weakest digits: 5 (recall 0.979) and 4 (most common confusion: 4 → 9, 10 cases)
- Fallback: if the MNIST download fails, the notebook falls back to sklearn `load_digits` resized to 28×28 and runs identically.

For comparison, the reference implementation reports 98.7% validation accuracy with the same architecture shape on the Kaggle Digit Recognizer data.

## How to run

```bash
jupyter nbconvert --to notebook --execute --inplace Lab_08_Image_Classification.ipynb
```

Requires `tensorflow`, `numpy`, `scikit-learn`, `matplotlib`. MNIST downloads on first run (~11 MB); no other download is needed. Runs on CPU in ~2 minutes.

## Reference note

Architecture shape only (Conv32 → Conv64 → Dense128 → Dropout 0.3) follows the Arham Lab 8 reference. All code here was written from scratch; nothing was copied.
