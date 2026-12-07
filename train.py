"""Train and compare SMS scam detectors, focusing on Filipino / Taglish texts.

The experiment, IOAI style: one metric (F1 on the scam class), several models,
and an honest look at what happens when the training data doesn't match the
messages you actually care about.

  1. English only: train on the UCI SMS Spam Collection, test on PH texts
  2. PH only: 5-fold cross validation on the PH texts
  3. English + PH: same folds, but each training fold also gets the UCI data
  4. English + PH weighted: same as 3, but each PH text counts PH_WEIGHT times,
     so 5.5k English texts don't drown out ~100 Taglish ones

v2 adds real PH texts from Kaggle (see get_data.py) and tests on a whole
phone the model never trained on:

    .venv/bin/python get_data.py    # download the real texts once
    .venv/bin/python train.py       # v2 experiment, saves model.pkl
    .venv/bin/python train.py --v1  # the original v1 experiment
"""
import os, pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
PH_WEIGHT = 20     # each hand-written PH text counts 20x (122 x 20 = ~2.4k)
REAL_WEIGHT = 2    # each real PH text counts 2x (2.8k x 2 = ~5.6k, about the UCI size)


def load():
    uci = pd.read_csv(os.path.join(HERE, "data", "uci", "SMSSpamCollection"),
                      sep="\t", names=["label", "text"], quoting=3)
    uci["y"] = (uci.label == "spam").astype(int)
    ph = pd.read_csv(os.path.join(HERE, "data", "ph_sms.tsv"), sep="\t", quoting=3)
    ph["y"] = (ph.label == "scam").astype(int)
    return uci[["text", "y"]], ph[["text", "y"]]


# word n-grams vs character n-grams: char n-grams cope better with Taglish,
# typos and made-up spellings ("pa-send", "gcash-claim-ph.top")
def models():
    word = lambda: TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    char = lambda: TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
    return {
        "naive bayes (words)":   lambda: make_pipeline(word(), MultinomialNB(alpha=0.1)),
        "logistic reg (words)":  lambda: make_pipeline(word(), LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
        "logistic reg (chars)":  lambda: make_pipeline(char(), LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
        "linear svm (chars)":    lambda: make_pipeline(char(), LinearSVC(C=1, class_weight="balanced")),
    }


def fit(model, df, w=None):
    """fit a pipeline, passing per-sample weights to its last step"""
    if w is None:
        return model.fit(df.text, df.y)
    return model.fit(df.text, df.y, **{model.steps[-1][0] + "__sample_weight": w})


def scores(y, p):
    return f1_score(y, p), precision_score(y, p, zero_division=0), recall_score(y, p)


def v1_experiment():
    """the original v1 experiment: cross validation on the hand-written PH texts"""
    uci, ph = load()
    print(f"UCI: {len(uci)} texts ({uci.y.mean():.0%} spam)   PH: {len(ph)} texts ({ph.y.mean():.0%} scam)\n")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(ph.text, ph.y))
    rows = []
    for name, make in models().items():
        # 1. English only -> PH
        m = make().fit(uci.text, uci.y)
        en = scores(ph.y, m.predict(ph.text))
        # 2-4. cross validation on PH: alone, with UCI, with UCI + PH weighted up
        only, both, wtd = [], [], []
        for tr, te in folds:
            a, b = ph.iloc[tr], ph.iloc[te]
            mix = pd.concat([uci, a])
            w = np.r_[np.ones(len(uci)), np.full(len(a), PH_WEIGHT)]
            only.append(scores(b.y, fit(make(), a).predict(b.text)))
            both.append(scores(b.y, fit(make(), mix).predict(b.text)))
            wtd.append(scores(b.y, fit(make(), mix, w).predict(b.text)))
        rows.append((name, en, *(np.mean(x, axis=0) for x in (only, both, wtd))))

    print(f"{'F1 on PH scam texts':22} {'english only':>13} {'PH only':>9} {'eng+PH':>8} {'eng+PH weighted':>16}")
    for name, en, only, both, wtd in rows:
        print(f"{name:22} {en[0]:13.2f} {only[0]:9.2f} {both[0]:8.2f} {wtd[0]:16.2f}")
    print("\n(precision / recall, eng+PH weighted)")
    for name, *_, wtd in rows:
        print(f"  {name:20} precision {wtd[1]:.2f}  recall {wtd[2]:.2f}")


def load_real(name):
    path = os.path.join(HERE, "data", name + ".tsv")
    if not os.path.exists(path):
        raise SystemExit("real PH data missing: run  .venv/bin/python get_data.py  first")
    df = pd.read_csv(path, sep="\t", quoting=3)
    df["y"] = (df.label == "scam").astype(int)
    return df[["text", "y"]]


def main():
    """v2: train on real PH texts too, test on a real phone the model never saw"""
    uci, fake = load()                                   # english + hand-written PH
    real, test = load_real("real_train"), load_real("real_test")
    print(f"train: UCI {len(uci)}, hand-written PH {len(fake)}, real PH {len(real)}")
    print(f"test:  {len(test)} real texts from a different phone ({test.y.mean():.0%} scam)\n")

    # what each setup trains on: (data, weight per text). weights were picked
    # before looking at the test set: each PH set adds up to roughly the UCI size
    setups = {
        "english only":     lambda r, f: [(uci, 1)],
        "v1: eng+fake PH":  lambda r, f: [(uci, 1), (f, PH_WEIGHT)],
        "real PH only":     lambda r, f: [(r, 1)],
        "v2: eng+fake+real": lambda r, f: [(uci, 1), (f, PH_WEIGHT), (r, REAL_WEIGHT)],
    }

    def train(make, parts):
        df = pd.concat([d for d, _ in parts])
        w = np.concatenate([np.full(len(d), wt, dtype=float) for d, wt in parts])
        return fit(make(), df, w)

    # The real datasets only have texts from companies (banks, telcos, gov) and
    # spam. Nobody shared their personal chats. So we also check every setup on
    # the hand-written personal / family texts, with cross validation, and pick
    # the final model on these cross validation scores only. The test phone is
    # used once, for the final score.
    rf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(real.text, real.y))
    ff = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(fake.text, fake.y))
    cv, results = {}, {}
    for name, make in models().items():
        for setup, parts in setups.items():
            a, b = [], []
            for (rt, rv), (ft, fv) in zip(rf, ff):
                m = train(make, parts(real.iloc[rt], fake.iloc[ft]))
                a.append(f1_score(real.y.iloc[rv], m.predict(real.text.iloc[rv])))
                b.append(f1_score(fake.y.iloc[fv], m.predict(fake.text.iloc[fv])))
            cv[name, setup] = (np.mean(a), np.mean(b))
            m = train(make, parts(real, fake))
            results[name, setup] = (m, scores(test.y, m.predict(test.text)))

    print("F1 scores. test phone = real texts from a phone never trained on")
    print("           cv real / cv hand-written = cross validation (for picking)\n")
    print(f"{'model':22} {'setup':18} {'test phone':>10} {'cv real':>8} {'cv hand-written':>16}")
    for (name, setup), (a, b) in cv.items():
        print(f"{name:22} {setup:18} {results[name, setup][1][0]:10.2f} {a:8.2f} {b:16.2f}")

    best = max(models(), key=lambda n: np.mean(cv[n, "v2: eng+fake+real"]))
    print(f"\npicked (best average cv, v2 setup): {best}\n")
    for setup in ("v1: eng+fake PH", "v2: eng+fake+real"):
        f1, p, r = results[best, setup][1]
        print(f"  {setup:18} test phone F1 {f1:.2f}  precision {p:.2f}  recall {r:.2f}")

    m = results[best, "v2: eng+fake+real"][0]
    pred = m.predict(test.text)
    missed = test[(test.y == 1) & (pred == 0)].text
    flagged = test[(test.y == 0) & (pred == 1)].text
    print(f"\nmissed scams: {len(missed)} of {test.y.sum()}")
    for t in missed.head(5):
        print("  -", t[:110])
    print(f"normal texts flagged as scam: {len(flagged)} of {(test.y == 0).sum()}")
    for t in flagged.head(5):
        print("  -", t[:110])

    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump({"name": f"{best}, v2", "model": m}, f)
    print(f"\nsaved model.pkl ({best}, v2 setup; the test phone is NOT in its training data)")


if __name__ == "__main__":
    import sys
    v1_experiment() if "--v1" in sys.argv else main()
