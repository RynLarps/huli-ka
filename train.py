"""Train and compare SMS scam detectors, focusing on Filipino / Taglish texts.

The experiment, IOAI style: one metric (F1 on the scam class), several models,
and an honest look at what happens when the training data doesn't match the
messages you actually care about.

  1. English only: train on the UCI SMS Spam Collection, test on PH texts
  2. PH only: 5-fold cross validation on the PH texts
  3. English + PH: same folds, but each training fold also gets the UCI data
  4. English + PH weighted: same as 3, but each PH text counts PH_WEIGHT times,
     so 5.5k English texts don't drown out ~100 Taglish ones

    .venv/bin/python train.py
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
PH_WEIGHT = 20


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


def main():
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

    # final model: best weighted setup, trained on everything
    best = max(rows, key=lambda r: r[4][0])[0]
    allx = pd.concat([uci, ph])
    w = np.r_[np.ones(len(uci)), np.full(len(ph), PH_WEIGHT)]
    final = fit(models()[best](), allx, w)
    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump({"name": best, "model": final}, f)
    print(f"\nsaved model.pkl ({best}, trained on all {len(allx)} texts, PH weighted x{PH_WEIGHT})")


if __name__ == "__main__":
    main()
