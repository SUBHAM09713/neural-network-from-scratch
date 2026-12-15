import numpy as np
import pytest

from src.nn import SGD, Adam, Dense, Dropout, Network, ReLU, accuracy, cross_entropy, mlp, softmax, train


def numeric_grad(f, p, eps=1e-6):
    g = np.zeros_like(p)
    it = np.nditer(p, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = p[i]
        p[i] = old + eps; plus = f()
        p[i] = old - eps; minus = f()
        p[i] = old
        g[i] = (plus - minus) / (2 * eps)
    return g


def test_backprop_matches_numerical_gradients():
    """The core check: analytic gradients from backward() equal finite differences."""
    rng = np.random.default_rng(1)
    net = mlp([5, 7, 6, 3], seed=1)
    x, y = rng.normal(size=(4, 5)), np.array([0, 2, 1, 2])
    loss = lambda: cross_entropy(net.forward(x), y)[0]
    _, grad = cross_entropy(net.forward(x), y)
    net.backward(grad)
    for p, g in net.params():
        assert np.allclose(g, numeric_grad(loss, p), atol=1e-6, rtol=1e-4)


def test_softmax_is_stable_and_sums_to_one():
    p = softmax(np.array([[1000.0, 1000.0, 0.0], [-5.0, 0.0, 5.0]]))
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(1), 1)
    assert np.isclose(p[0, 0], 0.5)


def test_dropout_is_off_at_test_time_and_keeps_the_mean():
    d = Dropout(0.5, np.random.default_rng(0))
    x = np.ones((2000, 50))
    assert np.array_equal(d.forward(x, train=False), x)
    assert abs(d.forward(x, train=True).mean() - 1) < 0.02


@pytest.mark.parametrize("make_opt", [lambda p: SGD(p, lr=0.5, momentum=0.9), lambda p: Adam(p, lr=0.01)])
def test_learns_a_nonlinear_problem(make_opt):
    """Two interleaved spirals: a linear model can't separate them, a small MLP can."""
    rng = np.random.default_rng(0)
    n = 300
    t = rng.uniform(0.5, 3 * np.pi, n)
    cls = rng.integers(0, 2, n)
    r = t / (3 * np.pi)
    x = np.c_[r * np.cos(t + np.pi * cls), r * np.sin(t + np.pi * cls)] + rng.normal(0, 0.02, (n, 2))
    net = mlp([2, 64, 64, 2], seed=0)
    train(net, make_opt(net.params()), x, cls, x, cls, epochs=300, batch_size=64, log=lambda h: None)
    assert accuracy(net, x, cls) > 0.95
    linear = mlp([2, 2], seed=0)
    train(linear, Adam(linear.params(), lr=0.05), x, cls, x, cls, epochs=100, log=lambda h: None)
    assert accuracy(linear, x, cls) < 0.75


def test_train_restores_best_epoch():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(64, 4)), rng.integers(0, 3, 64)
    net = mlp([4, 8, 3])
    hist = train(net, SGD(net.params(), lr=0.1), x, y, x, y, epochs=5, log=lambda h: None)
    assert abs(accuracy(net, x, y) - max(h["val_acc"] for h in hist)) < 1e-4
