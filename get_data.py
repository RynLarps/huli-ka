"""Download real Philippine SMS datasets from Kaggle and build a train / test split.

    .venv/bin/python get_data.py

Three people shared the texts their own phones received:

  bwando  bwandowando/philippine-spam-sms-messages     spam only    CC BY-NC-SA 4.0
  onzero  onzero0/tagalog-sms                          spam + ok    CC0
  scott   scottleechua/ph-spam-marketing-sms-w-timestamps  spam + ok    CC BY 4.0

The test set is one whole phone (scott). The model never trains on anything
from it, so the test score says how well Huli Ka works on a stranger's phone.
Any test text that also shows up in training (same mass-sent spam) is removed
from the test set, so the score is only on messages the model has never seen.

The raw files are not committed (licenses + they're other people's inboxes);
this script re-downloads them.
"""
import csv, io, os, re, urllib.request, zipfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "real")
SOURCES = {
    "bwando": ("bwandowando/philippine-spam-sms-messages", "SPAM_SMS.csv"),
    "onzero": ("onzero0/tagalog-sms", "tagalog-sms.xlsx"),
    "scott":  ("scottleechua/ph-spam-marketing-sms-w-timestamps", "text-messages.csv"),
}
# dataset category -> our label. "spam" in these sets is mostly illegal online
# casinos, phishing, fake jobs and loan spam from random numbers.
LABEL = {"spam": "scam", "ads": "ok", "notifs": "ok", "otp": "ok", "OTP": "ok", "gov": "ok"}


def download(ref, fname):
    path = os.path.join(RAW, fname)
    if not os.path.exists(path):
        url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
        print("downloading", ref)
        data = urllib.request.urlopen(url).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            with open(path, "wb") as f:
                f.write(z.read(fname))
    return path


def load(name):
    ref, fname = SOURCES[name]
    path = download(ref, fname)
    if name == "bwando":
        df = pd.read_csv(path)
        df["category"] = "spam"
    elif name == "onzero":
        df = pd.read_excel(path)
    else:
        # a couple of rows have an extra comma-separated field, so parse by hand
        rows = list(csv.reader(open(path, encoding="utf-8")))
        df = pd.DataFrame([r[:3] + [r[-2], r[-1]] for r in rows[1:]],
                          columns=["date-received", "date-read", "sender", "category", "text"])
    df["text"] = df.text.astype(str).str.strip()
    df = df[~df.text.str.contains("<REDACTED>|<BLANK>") & (df.text.str.len() >= 15)]
    df = pd.DataFrame({"label": df.category.map(LABEL), "text": df.text, "source": name})
    return df.dropna()


def key(text):
    """same message with a different number / code in it counts as a duplicate"""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "0", text.lower())).strip()


def main():
    os.makedirs(RAW, exist_ok=True)
    train = pd.concat([load("bwando"), load("onzero")])
    test = load("scott")
    for df in (train, test):
        df["key"] = df.text.map(key)
    train = train.drop_duplicates("key")
    test = test.drop_duplicates("key")
    seen = test.key.isin(set(train.key))
    print(f"removed {seen.sum()} test texts that also appear in training")
    test = test[~seen]
    for name, df in (("real_train", train), ("real_test", test)):
        with open(os.path.join(HERE, "data", name + ".tsv"), "w", encoding="utf-8") as f:
            f.write("label\ttext\tsource\n")
            for r in df.itertuples():
                f.write(f"{r.label}\t{' '.join(r.text.split())}\t{r.source}\n")  # one text per line
        print(f"{name}: {len(df)} texts, {df.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
