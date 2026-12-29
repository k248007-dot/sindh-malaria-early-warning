"""A small LSTM regressor written in NumPy (forward pass, backprop-through-time, Adam).

Input: X_seq (N, T, F) sequence features, X_stat (N, S) static features.
Model: LSTM(F -> H) over T steps; output y_hat = W_o [h_T ; X_stat] + b_o.
Loss: mean squared error. Training uses full-batch Adam with early stopping.
"""
import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMRegressor:
    def __init__(self, hidden=16, lr=0.01, epochs=600, l2=1e-4, patience=60, seed=0):
        self.H, self.lr, self.epochs, self.l2, self.patience, self.seed = hidden, lr, epochs, l2, patience, seed

    # ---------- parameters
    def _init(self, F, S):
        rng = np.random.default_rng(self.seed)
        H = self.H
        k = 1.0 / np.sqrt(H)
        self.p = {
            "W": rng.uniform(-k, k, (F + H, 4 * H)),       # gates: i, f, g, o
            "b": np.zeros(4 * H),
            "Wo": rng.uniform(-k, k, (H + S, 1)),
            "bo": np.zeros(1),
        }
        self.p["b"][H:2 * H] = 1.0                          # forget-gate bias
        self.m = {k_: np.zeros_like(v) for k_, v in self.p.items()}
        self.v = {k_: np.zeros_like(v) for k_, v in self.p.items()}
        self.t = 0

    # ---------- forward
    def _forward(self, Xs, Xt, p):
        N, T, F = Xs.shape
        H = self.H
        h = np.zeros((N, H)); c = np.zeros((N, H))
        cache = []
        for t in range(T):
            z = np.concatenate([Xs[:, t, :], h], axis=1)
            a = z @ p["W"] + p["b"]
            i, f, g, o = _sig(a[:, :H]), _sig(a[:, H:2*H]), np.tanh(a[:, 2*H:3*H]), _sig(a[:, 3*H:])
            c_new = f * c + i * g
            h_new = o * np.tanh(c_new)
            cache.append((z, i, f, g, o, c, c_new))
            h, c = h_new, c_new
        u = np.concatenate([h, Xt], axis=1)
        yhat = (u @ p["Wo"] + p["bo"]).ravel()
        return yhat, (cache, h, u)

    def _loss_grad(self, Xs, Xt, y, p):
        N, T, F = Xs.shape
        H = self.H
        yhat, (cache, hT, u) = self._forward(Xs, Xt, p)
        r = yhat - y
        loss = np.mean(r ** 2) + self.l2 * (np.sum(p["W"] ** 2) + np.sum(p["Wo"] ** 2))
        dy = (2.0 / N) * r[:, None]
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wo"] = u.T @ dy + 2 * self.l2 * p["Wo"]
        g["bo"] = dy.sum(0)
        dh = (dy @ p["Wo"].T)[:, :H]
        dc = np.zeros((N, H))
        for t in reversed(range(T)):
            z, i, f, gg, o, c_prev, c = cache[t]
            tc = np.tanh(c)
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            di, df, dg = dc * gg, dc * c_prev, dc * i
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - gg ** 2), do * o * (1 - o)], axis=1)
            g["W"] += z.T @ da
            g["b"] += da.sum(0)
            dz = da @ p["W"].T
            dh = dz[:, F:]
            dc = dc * f
        g["W"] += 2 * self.l2 * p["W"]
        return loss, g

    # ---------- training
    def fit(self, Xs, Xt, y, Xs_val=None, Xt_val=None, y_val=None):
        self._init(Xs.shape[2], Xt.shape[1])
        b1, b2, eps = 0.9, 0.999, 1e-8
        best, best_p, wait = np.inf, None, 0
        for ep in range(self.epochs):
            _, g = self._loss_grad(Xs, Xt, y, self.p)
            self.t += 1
            for k in self.p:
                gk = np.clip(g[k], -5, 5)
                self.m[k] = b1 * self.m[k] + (1 - b1) * gk
                self.v[k] = b2 * self.v[k] + (1 - b2) * gk ** 2
                mh, vh = self.m[k] / (1 - b1 ** self.t), self.v[k] / (1 - b2 ** self.t)
                self.p[k] = self.p[k] - self.lr * mh / (np.sqrt(vh) + eps)
            if y_val is not None and len(y_val):
                vl = np.mean((self.predict(Xs_val, Xt_val) - y_val) ** 2)
                if vl < best - 1e-6:
                    best, best_p, wait = vl, {k: v.copy() for k, v in self.p.items()}, 0
                else:
                    wait += 1
                    if wait > self.patience:
                        break
        if best_p is not None:
            self.p = best_p
        self.n_epochs_ = ep + 1
        return self

    def predict(self, Xs, Xt):
        return self._forward(Xs, Xt, self.p)[0]


def gradient_check(seed=1):
    rng = np.random.default_rng(seed)
    N, T, F, S = 7, 4, 3, 2
    Xs, Xt, y = rng.normal(size=(N, T, F)), rng.normal(size=(N, S)), rng.normal(size=N)
    m = LSTMRegressor(hidden=5, seed=seed); m._init(F, S)
    _, g = m._loss_grad(Xs, Xt, y, m.p)
    worst = 0.0
    for k in m.p:
        it = np.nditer(m.p[k], flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = m.p[k][idx]
            m.p[k][idx] = old + 1e-5; lp, _ = m._loss_grad(Xs, Xt, y, m.p)
            m.p[k][idx] = old - 1e-5; lm, _ = m._loss_grad(Xs, Xt, y, m.p)
            m.p[k][idx] = old
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - g[k][idx]) / max(1e-8, abs(num) + abs(g[k][idx])))
    return worst


if __name__ == "__main__":
    print("max relative gradient error:", gradient_check())
