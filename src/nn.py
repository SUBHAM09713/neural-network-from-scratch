"""A small neural network library in NumPy: layers, loss, optimisers, training loop.

Everything a framework normally hides is written out: the forward pass, the backward
pass (chain rule, layer by layer) and the parameter updates.
"""

from __future__ import annotations

import numpy as np


class Dense:
    """y = x @ W + b.  He initialisation, because the next layer is a ReLU."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, train=True):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad):
        # dL/dW = x^T · dL/dy ,  dL/db = sum over the batch ,  dL/dx = dL/dy · W^T
        self.dW[...] = self.x.T @ grad
        self.db[...] = grad.sum(axis=0)
        return grad @ self.W.T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def forward(self, x, train=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask

    def params(self):
        return []


class Dropout:
    """Inverted dropout: scale at training time so nothing changes at test time."""

    def __init__(self, p: float, rng: np.random.Generator):
        self.p, self.rng = p, rng

    def forward(self, x, train=True):
        if not train or self.p == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p) / (1 - self.p)
        return x * self.mask

    def backward(self, grad):
        return grad if self.mask is None else grad * self.mask

    def params(self):
        return []


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)          # subtract the max: avoids overflow in exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    """Mean cross-entropy and its gradient w.r.t. the logits: (softmax - onehot) / n."""
    n = len(y)
    p = softmax(logits)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    grad = p.copy()
    grad[np.arange(n), y] -= 1
    return loss, grad / n


class Network:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x, train=True):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def predict(self, x, batch=4096):
        return np.concatenate([self.forward(x[i:i + batch], train=False).argmax(1)
                               for i in range(0, len(x), batch)])


def mlp(sizes: list[int], dropout: float = 0.0, seed: int = 0) -> Network:
    """sizes = [784, 256, 128, 10] -> Dense-ReLU-(Dropout)-Dense-ReLU-(Dropout)-Dense."""
    rng = np.random.default_rng(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Dense(a, b, rng))
        if i < len(sizes) - 2:
            layers.append(ReLU())
            if dropout:
                layers.append(Dropout(dropout, rng))
    return Network(layers)


class SGD:
    """Plain SGD, or with momentum (a running average of past gradients)."""

    def __init__(self, params, lr=0.1, momentum=0.0, weight_decay=0.0):
        self.params, self.lr, self.mu, self.wd = params, lr, momentum, weight_decay
        self.v = [np.zeros_like(p) for p, _ in params]

    def step(self):
        for (p, g), v in zip(self.params, self.v):
            g = g + self.wd * p if p.ndim > 1 else g     # weight decay on weights, not biases
            v *= self.mu
            v -= self.lr * g
            p += v


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, *betas, eps, weight_decay
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self):
        self.t += 1
        for (p, g), m, v in zip(self.params, self.m, self.v):
            g = g + self.wd * p if p.ndim > 1 else g
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1 ** self.t)           # bias correction for the first steps
            v_hat = v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def accuracy(net, x, y):
    return float((net.predict(x) == y).mean())


def train(net, opt, x, y, x_val, y_val, epochs=10, batch_size=128, seed=0, lr_decay=1.0, log=print):
    """Mini-batch training. Returns per-epoch history; keeps the weights of the best val epoch."""
    rng = np.random.default_rng(seed)
    history, best, best_params = [], -1.0, None
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        losses = []
        for i in range(0, len(x), batch_size):
            idx = order[i:i + batch_size]
            loss, grad = cross_entropy(net.forward(x[idx]), y[idx])
            net.backward(grad)
            opt.step()
            losses.append(loss)
        opt.lr *= lr_decay
        val_loss, _ = cross_entropy(net.forward(x_val, train=False), y_val)
        h = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
             "val_loss": round(float(val_loss), 4), "val_acc": round(accuracy(net, x_val, y_val), 4)}
        history.append(h)
        log(h)
        if h["val_acc"] > best:
            best, best_params = h["val_acc"], [p.copy() for p, _ in net.params()]
    for (p, _), saved in zip(net.params(), best_params):
        p[...] = saved
    return history
