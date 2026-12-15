"""Train three models on MNIST and compare them on the official test set.

1. softmax regression (no hidden layer): the linear baseline
2. MLP 784-256-128-10, SGD with momentum
3. same MLP, Adam + dropout 0.2

Model choice uses validation accuracy only; the test set is scored once per model at the end.
Usage:  python -m src.train [--epochs 20]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.data import load_mnist
from src.nn import SGD, Adam, accuracy, mlp, train

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = {
    "softmax_regression": dict(sizes=[784, 10], dropout=0.0, opt="adam", lr=1e-3),
    "mlp_sgd_momentum": dict(sizes=[784, 256, 128, 10], dropout=0.0, opt="sgd", lr=0.05),
    "mlp_adam_dropout": dict(sizes=[784, 256, 128, 10], dropout=0.2, opt="adam", lr=1e-3),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args(argv)
    (x, y), (xv, yv), (xt, yt) = load_mnist()
    print(f"train {len(x)}, val {len(xv)}, test {len(xt)}")
    results, histories, best_name, best_val = {}, {}, None, -1
    for name, cfg in EXPERIMENTS.items():
        net = mlp(cfg["sizes"], dropout=cfg["dropout"], seed=0)
        opt = (SGD(net.params(), lr=cfg["lr"], momentum=0.9) if cfg["opt"] == "sgd"
               else Adam(net.params(), lr=cfg["lr"]))
        t0 = time.time()
        hist = train(net, opt, x, y, xv, yv, epochs=a.epochs, batch_size=128, lr_decay=0.9,
                     log=lambda h, n=name: print(n, h, flush=True))
        val = max(h["val_acc"] for h in hist)
        n_params = sum(p.size for p, _ in net.params())
        results[name] = {"val_acc": val, "test_acc": round(accuracy(net, xt, yt), 4),
                         "params": int(n_params), "seconds": round(time.time() - t0, 1), **cfg}
        histories[name] = hist
        print(name, results[name], flush=True)
        if val > best_val:
            best_name, best_val, best_net = name, val, net
    pred = best_net.predict(xt)
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (yt, pred), 1)
    out = {"best_by_validation": best_name, "models": results, "confusion_matrix": cm.tolist(),
           "per_class_test_acc": {str(c): round(cm[c, c] / cm[c].sum(), 4) for c in range(10)}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/metrics.json").write_text(json.dumps(out, indent=2))
    (ROOT / "results/history.json").write_text(json.dumps(histories, indent=2))
    np.savez_compressed(ROOT / "results/best_model.npz",
                        **{f"p{i}": p.astype(np.float32) for i, (p, _) in enumerate(best_net.params())})
    wrong = np.flatnonzero(pred != yt)[:24]
    np.savez_compressed(ROOT / "results/mistakes.npz", x=xt[wrong], y=yt[wrong], pred=pred[wrong])
    from src.plots import make_all
    make_all(ROOT)
    print(json.dumps({k: (v["val_acc"], v["test_acc"]) for k, v in results.items()}))


if __name__ == "__main__":
    main()
