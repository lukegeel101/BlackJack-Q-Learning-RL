"""Train the composition-aware betting model on exact round EVs.

`BetValueNet` maps the pre-deal composition (15 features) to the expected
result of the next round. The targets come from gen_bet_dataset.py and are
exact, so this is a small noise-free regression: the only question is how
well a small net can represent composition -> EV.

Reports, on a held-out exact benchmark, how the net and the Hi-Lo true count
compare as predictors of the true EV. score_bet.py gives the fuller scoring.

Run:
    python train_bet_value.py --train bet_train.npz --bench bet_bench.npz
    python calibrate_bet_ramp.py --model bet_value_net.pt      # then the ramp
"""
import argparse
import time

import numpy as np
import torch
import torch.optim as optim

from agents import BetValueNet, pick_device


def fit(X, y, hidden, epochs, lr, batch_size, seed, device, Xval=None, yval=None):
    """Fit on standardized inputs and targets, then fold both scalings into
    the weights so the saved net consumes raw features and emits raw EV."""
    torch.manual_seed(seed)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
    y_mu, y_sd = float(y.mean()), float(y.std())
    Xt = torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(((y - y_mu) / y_sd).astype(np.float32)).to(device)

    net = BetValueNet(hidden_dim=hidden).to(device)
    opt = optim.Adam(net.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xt)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = ((net(Xt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if Xval is not None and (ep % max(1, epochs // 10) == 0):
            net.eval()
            with torch.no_grad():
                xv = torch.from_numpy(((Xval - mu) / sd).astype(np.float32))
                pv = net(xv.to(device)).cpu().numpy() * y_sd + y_mu
            rmse = float(np.sqrt(((pv - yval) ** 2).mean()))
            print(f"  epoch {ep:>4}/{epochs}  bench RMSE {rmse * 100:.4f}% "
                  f" corr {np.corrcoef(pv, yval)[0, 1]:.4f}")

    # Fold the standardization into the first and last layers.
    with torch.no_grad():
        mu_t = torch.from_numpy(mu.astype(np.float32)).to(device)
        sd_t = torch.from_numpy(sd.astype(np.float32)).to(device)
        net.fc1.bias -= net.fc1.weight @ (mu_t / sd_t)
        net.fc1.weight /= sd_t
        net.fc3.weight *= y_sd
        net.fc3.bias.mul_(y_sd).add_(y_mu)
    net.eval()
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='bet_train.npz')
    p.add_argument('--bench', default='bet_bench.npz')
    p.add_argument('--save-path', default='bet_value_net.pt')
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    np.random.seed(a.seed)
    device = pick_device(None)

    tr, be = np.load(a.train), np.load(a.bench)
    X = tr['bet_features'].astype(np.float64)
    y = tr['true_ev'].astype(np.float64)
    Xb = be['bet_features'].astype(np.float64)
    yb = be['true_ev'].astype(np.float64)
    print(f"train {len(X):,} exact-EV compositions, bench {len(Xb):,}, "
          f"{X.shape[1]} features")

    t0 = time.time()
    net = fit(X, y, a.hidden, a.epochs, a.lr, a.batch_size, a.seed, device,
              Xb, yb)
    print(f"trained in {time.time() - t0:.0f}s")

    with torch.no_grad():
        pred = net(torch.from_numpy(Xb.astype(np.float32)).to(device)).cpu().numpy()

    # Hi-Lo's best linear use of the true count, fitted on the training set.
    slope, intercept = np.polyfit(tr['true_count'], y, 1)
    tc_pred = slope * be['true_count'] + intercept

    def rmse(x):
        return float(np.sqrt(((x - yb) ** 2).mean())) * 100

    print("\nHeld-out exact benchmark (true EV sd "
          f"{yb.std() * 100:.3f}%):")
    print(f"  {'signal':<22}{'corr with true EV':>20}{'RMSE':>10}")
    print(f"  {'Hi-Lo true count':<22}"
          f"{np.corrcoef(be['true_count'], yb)[0, 1]:>20.4f}{rmse(tc_pred):>9.4f}%")
    print(f"  {'composition net':<22}"
          f"{np.corrcoef(pred, yb)[0, 1]:>20.4f}{rmse(pred):>9.4f}%")
    print(f"  Hi-Lo linear fit: EV = {intercept * 100:+.3f}% "
          f"{slope * 100:+.3f}% per true count")

    torch.save({'net': net.state_dict(), 'input_dim': X.shape[1],
                'trained_on': a.train}, a.save_path)
    print(f"\nSaved -> {a.save_path}  (no ramp yet: run calibrate_bet_ramp.py)")


if __name__ == '__main__':
    main()
