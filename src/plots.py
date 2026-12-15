"""Charts for the README, made from results/ (so they can be redrawn without retraining)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

NAMES = {"softmax_regression": "Softmax regression", "mlp_sgd_momentum": "MLP, SGD + momentum",
         "mlp_adam_dropout": "MLP, Adam + dropout"}


def make_all(root: Path):
    res, assets = root / "results", root / "assets"
    assets.mkdir(exist_ok=True)
    hist = json.loads((res / "history.json").read_text())
    m = json.loads((res / "metrics.json").read_text())

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=120)
    for name, h in hist.items():
        e = [r["epoch"] for r in h]
        ax[0].plot(e, [r["train_loss"] for r in h], label=NAMES[name])
        ax[1].plot(e, [100 * r["val_acc"] for r in h], label=NAMES[name])
    ax[0].set(xlabel="epoch", ylabel="training loss", title="Training loss")
    ax[1].set(xlabel="epoch", ylabel="validation accuracy (%)", title="Validation accuracy", ylim=(90, 100))
    for a in ax:
        a.grid(alpha=.3); a.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(assets / "training_curves.png"); plt.close(fig)

    cm = np.array(m["confusion_matrix"])
    off = cm.copy(); np.fill_diagonal(off, 0)
    fig, ax = plt.subplots(figsize=(5, 4.4), dpi=120)
    im = ax.imshow(off, cmap="Reds")
    for i in range(10):
        for j in range(10):
            if off[i, j]:
                ax.text(j, i, off[i, j], ha="center", va="center", fontsize=7)
    ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true digit",
           title=f"Test mistakes ({NAMES[m['best_by_validation']]})")
    fig.colorbar(im, fraction=.046); fig.tight_layout(); fig.savefig(assets / "confusion_matrix.png"); plt.close(fig)

    mk = np.load(res / "mistakes.npz")
    fig, axes = plt.subplots(3, 8, figsize=(9, 3.8), dpi=120)
    for a, img, t, p in zip(axes.flat, mk["x"], mk["y"], mk["pred"]):
        a.imshow(img.reshape(28, 28), cmap="gray_r"); a.set_title(f"true {t} / said {p}", fontsize=7); a.axis("off")
    fig.suptitle("Some test digits the network got wrong", fontsize=10)
    fig.tight_layout(); fig.savefig(assets / "mistakes.png"); plt.close(fig)
