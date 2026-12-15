# 🧠 Neural Network from Scratch (NumPy only)

[![tests](https://github.com/SUBHAM09713/neural-network-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/neural-network-from-scratch/actions/workflows/tests.yml)

> **Highlights**
> - A small deep-learning library in **~200 lines of NumPy**: dense layers, ReLU, dropout, softmax cross-entropy, backpropagation, SGD with momentum and Adam. No PyTorch, no autograd
> - Backprop is verified against **numerical gradients** (finite differences) in the tests
> - **98.29%** on the official MNIST test set (10,000 digits), vs **92.5%** for a linear baseline written with the same code
>
> **Tech:** Python · NumPy · matplotlib · pytest

## Why

Frameworks hide the most important part of deep learning: how the gradient of the loss reaches every weight. Writing it by hand means every step is visible:

```
forward:   x → Dense → ReLU → Dropout → Dense → ReLU → Dropout → Dense → softmax → loss
backward:  dL/dlogits = (softmax − one_hot) / n
           Dense:   dW = xᵀ · grad,   db = Σ grad,   grad_in = grad · Wᵀ
           ReLU:    grad_in = grad · [x > 0]
           Dropout: grad_in = grad · mask / (1 − p)
```

| Piece | Detail |
|---|---|
| Initialisation | He (normal, std √(2/n_in)), suited to ReLU |
| Softmax | Max subtracted before `exp`, so large logits don't overflow (tested) |
| Dropout | "Inverted" dropout: scaled at training time, a no-op at test time (tested) |
| Optimisers | SGD with momentum and weight decay; Adam with bias correction |
| Training | Shuffled mini-batches of 128, learning rate × 0.9 per epoch, weights of the best validation epoch kept |

## Tests

`pytest` (runs in about a second, no data needed):
- **Gradient check:** for a 3-layer network, every analytic gradient from `backward()` matches a central finite difference (tolerance 1e-6).
- **Learns a non-linear problem:** on two interleaved spirals the MLP reaches > 95% accuracy with both optimisers, while a linear model stays below 75%.
- Softmax stability, dropout behaviour, and restoring the best epoch.

## Results on MNIST

Data: [MNIST](https://huggingface.co/datasets/ylecun/mnist) (LeCun et al.). 54,000 images for training, 6,000 held out for validation (model choice uses only these), and the official 10,000-image test set used once at the end. 20 epochs each, on a laptop CPU.

| Model | Parameters | Validation | **Test** |
|---|---|---|---|
| Softmax regression (no hidden layer) | 7,850 | 92.25% | **92.50%** |
| MLP 784-256-128-10, SGD + momentum | 235,146 | 97.92% | **98.04%** |
| MLP 784-256-128-10, Adam + dropout 0.2 | 235,146 | 98.00% | **98.29%** |

![training curves](assets/training_curves.png)

- **Hidden layers matter most:** going from a linear model to the MLP cuts the test error from 7.5% to under 2%.
- **Dropout mainly fights overfitting.** Without it, the SGD network drives its training loss to 0.0025 while its validation loss rises from 0.082 to 0.087: it is memorising. With dropout, training loss stays at 0.015 and validation loss is lower (0.075). Test accuracy differs by only 0.25 percentage points, which is 25 images out of 10,000, so I wouldn't call one optimiser better on this evidence (one run each, one seed).
- Per-digit test accuracy ranges from 97.1% (digit 8) to 99.4% (digit 1).

![confusion matrix](assets/confusion_matrix.png)

The most common mistakes are 9 → 7 and 7 → 2 (9 each), then 5 → 3 and 9 → 4 (8 each): pairs that look alike when written quickly.

![mistakes](assets/mistakes.png)

**For context:** convolutional networks reach above 99.5% on MNIST, because they use the 2-D structure of the image that a fully connected network ignores. The point here is not the record but a correct, tested implementation.

## Run it

```bash
git clone https://github.com/SUBHAM09713/neural-network-from-scratch.git
cd neural-network-from-scratch
python -m pip install -r requirements.txt
pytest -q                          # gradient check and other tests
python -m src.train --epochs 20    # downloads MNIST, trains the three models
```

Trained weights of the best model are in `results/best_model.npz` (6 arrays: W and b for each layer).

## Project structure

```
├── src/
│   ├── nn.py      # layers, loss, optimisers, training loop
│   ├── data.py    # MNIST download and train/validation split
│   ├── train.py   # the three experiments
│   └── plots.py   # charts from results/
├── results/       # metrics.json, history.json, best_model.npz
└── tests/         # gradient check, spirals, stability tests
```

## Author

**Subham Tirkey** · [GitHub](https://github.com/SUBHAM09713) · [LinkedIn](https://www.linkedin.com/in/subham-tirkey-0bba392a6/)
