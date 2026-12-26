"""Stage 2, part 2: learn to predict where another car will turn.

Run:  python stage2.py
Needs: numpy, scikit-learn, and drivers.py in the same folder.

The model is chosen on validation cars. The test cars are used only for the final report.
"""
import json
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from drivers import GROUPS, MAX_AGE, make_cars, trust_indicator, trust_message_then_indicator

LOOKS = 5               # times each car is seen
MIN_GAIN = 0.01         # the network must beat logistic regression by this much log loss


def log_loss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def calibration_error(p, y, bins=10):
    """Average gap between how sure the model is and how often it is right (0 is perfect)."""
    sure, right = p.max(axis=1), p.argmax(axis=1) == y
    box = np.minimum((sure * bins).astype(int), bins - 1)
    return float(sum((box == b).mean() * abs(sure[box == b].mean() - right[box == b].mean())
                     for b in range(bins) if (box == b).any()))


def gain_interval(right_a, right_b, seed=0, rounds=2000):
    """95% interval for accuracy(a) - accuracy(b). Resamples whole cars, not single looks."""
    per_car = (right_a.astype(float) - right_b.astype(float)).reshape(-1, LOOKS).mean(axis=1)
    rng = np.random.default_rng(seed)
    means = [per_car[rng.integers(0, len(per_car), len(per_car))].mean() for _ in range(rounds)]
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def check(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  | {note}" if note else ""))
    return bool(ok)


def main():
    print(f"numpy {np.__version__}, scikit-learn {sklearn.__version__}\n")

    # different seeds give different drivers, so no test driver is seen in training
    X, y, _ = make_cars(6000, LOOKS, seed=1)
    Xv, yv, _ = make_cars(2000, LOOKS, seed=2)
    Xt, yt, age = make_cars(3000, LOOKS, seed=3)
    # a harder city: more careless drivers and more cars that never send messages
    Xh, yh, _ = make_cars(3000, LOOKS, seed=4, silent=0.6, careless=0.6)

    # the network stops after a fixed 60 passes, so the "not converged" notice is expected
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    network = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=60, random_state=0)).fit(X, y)

    print("CHECKS")
    checks = []
    X2, y2, _ = make_cars(6000, LOOKS, seed=1)
    checks.append(check("same seed gives the same cars", np.array_equal(X, X2) and np.array_equal(y, y2)))
    checks.append(check("no missing values", all(np.isfinite(a).all() for a in (X, Xv, Xt, Xh))))
    share = np.bincount(y, minlength=3) / len(y)
    checks.append(check("the three turns are balanced", abs(share - 1 / 3).max() < 0.02,
                        " / ".join(f"{s:.1%}" for s in share)))
    # Direct leak search: lane position is a random decimal, so a value found in both sets
    # would mean the same look was used for training and testing.
    shared = max(len(np.intersect1d(X[:, 4], A[:, 4])) for A in (Xv, Xt, Xh))
    checks.append(check("no training look appears in the other sets", shared == 0, f"{shared} shared"))
    # Shuffled answers hold nothing to learn. One shuffle can land above or below a pure guess by
    # luck, but the luck must cancel out over 100 shuffles. A leak would push them all one way.
    # The allowed gap is 4 standard errors, measured from the shuffles themselves.
    shuffle_rng = np.random.default_rng(5)
    lucky_acc, lucky_loss = [], []
    for _ in range(100):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, shuffle_rng.permutation(y))
        lucky_acc.append(m.score(Xt, yt))
        lucky_loss.append(log_loss(m.predict_proba(Xt), yt))
    gap = abs(np.mean(lucky_loss) - np.log(3))
    allowed = 4 * np.std(lucky_loss, ddof=1) / np.sqrt(len(lucky_loss))
    checks.append(check("shuffled answers: log loss averages to a guess", gap < allowed,
                        f"mean {np.mean(lucky_loss):.4f}, pure guessing {np.log(3):.4f}, gap {gap:.4f}, allowed {allowed:.4f}"))
    checks.append(check("shuffled answers: accuracy averages to a guess", abs(np.mean(lucky_acc) - 1 / 3) < 0.05,
                        f"mean {np.mean(lucky_acc):.1%}, single shuffles {min(lucky_acc):.1%} to {max(lucky_acc):.1%}"))
    checks.append(check("probabilities add up to 1", np.allclose(network.predict_proba(Xt).sum(axis=1), 1)))

    # choose the model on validation cars only
    val = {"logistic regression": log_loss(logistic.predict_proba(Xv), yv),
           "neural network": log_loss(network.predict_proba(Xv), yv)}
    chosen = ("neural network" if val["logistic regression"] - val["neural network"] >= MIN_GAIN
              else "logistic regression")
    model = network if chosen == "neural network" else logistic
    print("\nCHOICE (validation cars, lower log loss is better)")
    for name, v in val.items():
        print(f"  {name:<20} {v:.4f}")
    print(f"  chosen: {chosen}")

    results = {"validation_log_loss": val, "chosen": chosen}
    for label, A, b in (("TEST: new drivers", Xt, yt), ("TEST: harder city", Xh, yh)):
        print(f"\n{label}")
        print(f"  {'method':<28}{'accuracy':>9}{'log loss':>10}{'calib. error':>14}")
        block = {}
        for name, guess in (("indicator only", trust_indicator(A)),
                            ("message, then indicator", trust_message_then_indicator(A))):
            block[name] = {"accuracy": float((guess == b).mean())}
            print(f"  {name:<28}{block[name]['accuracy']:>9.1%}{'-':>10}{'-':>14}")
        for name, m in (("logistic regression", logistic), ("neural network", network)):
            p = m.predict_proba(A)
            block[name] = {"accuracy": float((p.argmax(axis=1) == b).mean()),
                           "log_loss": log_loss(p, b), "calibration_error": calibration_error(p, b)}
            r = block[name]
            print(f"  {name:<28}{r['accuracy']:>9.1%}{r['log_loss']:>10.4f}{r['calibration_error']:>14.3f}")
        right = model.predict(A) == b
        for name, guess in (("indicator only", trust_indicator(A)),
                            ("message, then indicator", trust_message_then_indicator(A))):
            lo, hi = gain_interval(right, guess == b)
            block[f"gain over {name}"] = [lo, hi]
            print(f"  chosen model beats '{name}' by {lo:+.1%} to {hi:+.1%} (95% interval)")
        results[label] = block

    print("\nACCURACY BY MESSAGE (chosen model, new drivers)")
    right = model.predict(Xt) == yt
    results["by_message"] = {}
    for name, rows in (("fresh, age 0-1", age <= 1), ("older, age 2+", (age >= 2) & (age < MAX_AGE)),
                       ("no message", age == MAX_AGE)):
        results["by_message"][name] = {"accuracy": float(right[rows].mean()), "rows": int(rows.sum())}
        print(f"  {name:<16}{right[rows].mean():>7.1%}   ({rows.sum()} looks)")

    print("\nWHICH CLUE MATTERS (accuracy lost when that clue is scrambled)")
    results["clue_importance"] = {}
    for name, cols in GROUPS.items():
        S = Xt.copy()
        order = np.random.default_rng(6).permutation(len(S))
        S[:, cols] = Xt[order][:, cols]
        drop = float(right.mean() - (model.predict(S) == yt).mean())
        results["clue_importance"][name] = drop
        print(f"  {name:<16}{drop:>7.1%}")

    passed = results["TEST: new drivers"]["gain over indicator only"][0] > 0
    strong = results["TEST: new drivers"]["gain over message, then indicator"][0] > 0
    print("\nVERDICT")
    print(f"  code checks passed: {sum(checks)}/{len(checks)}")
    print(f"  beats indicator only (needed to pass Stage 2): {'YES' if passed else 'NO'}")
    print(f"  beats message-then-indicator (tougher test):   {'YES' if strong else 'NO'}")
    results["checks_passed"], results["checks_total"] = sum(checks), len(checks)
    results["stage2_pass"] = bool(passed and all(checks))

    joblib.dump({"name": chosen, "model": model}, "intent_model.joblib")
    with open("stage2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("  saved intent_model.joblib and stage2_results.json")


if __name__ == "__main__":
    main()
