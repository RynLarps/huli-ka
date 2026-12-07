# huli ka

*huli ka* = "gotcha". a scam text detector for the philippines.

spots scam texts, the kind filipinos actually get: gcash "wrong send", fake j&t parcels, "ma nasira phone ko pa-load", part time jobs that pay 3k a day, online casino bonuses. works on english, tagalog and taglish.

```
$ .venv/bin/python predict.py "Kuya pa-load naman 300 dito sa bagong number ko, nasira phone ko"
SCAM        83%  Kuya pa-load naman 300 dito sa bagong number ko, nasira phone ko

$ .venv/bin/python predict.py "Pre, ml tayo mamaya? 9pm"
looks ok    12%  Pre, ml tayo mamaya? 9pm
```

## run it

```
bash run.sh                    # sets everything up the first time, then type texts to check
bash run.sh "your text here"   # check one text
```

or by hand:

```
python3 -m venv .venv
.venv/bin/pip install scikit-learn pandas numpy openpyxl

.venv/bin/python get_data.py   # downloads the real PH texts from kaggle (once)
.venv/bin/python train.py      # runs the v2 experiment and saves model.pkl
.venv/bin/python predict.py    # type texts and see what it thinks
```

## v2: testing on real filipino texts

v1 was trained and tested on texts i wrote myself. that's like grading your own exam. so for v2 i found real texts that people in the philippines actually received and shared on kaggle:

| dataset | what's in it | texts used | license |
|---|---|---|---|
| [bwandowando](https://www.kaggle.com/datasets/bwandowando/philippine-spam-sms-messages) | spam/scam texts one person got, 2018–2026 | 933 scam | CC BY-NC-SA 4.0 |
| [onzero0](https://www.kaggle.com/datasets/onzero0/tagalog-sms) | one person's inbox, 2021–2025, labeled | 478 scam, 1384 ok | CC0 |
| [scott lee chua](https://www.kaggle.com/datasets/scottleechua/ph-spam-marketing-sms-w-timestamps) | one person's inbox, 2022–2026, labeled | 562 scam, 889 ok | CC BY 4.0 |

"scam" here is what the dataset owners labeled spam: mostly illegal online casinos, fake bank / gcash / sss links, fake "earn 500 a day" jobs and loan spam. "ok" is texts from banks, telcos, gcash, gov advisories, otps.

**the test set is one whole phone (scott's) that the model never trains on.** that's the honest question: does huli ka work on a stranger's phone? i also removed any test text that appears in the training data (same mass-sent spam hitting different people), so it's only graded on messages it has never seen.

### results (F1 on the scam class)

| model | english only | v1: english + my texts | real PH only | **v2: english + my texts + real PH** |
|---|---|---|---|---|
| naive bayes (words) | 0.45 | 0.61 | 0.96 | 0.96 |
| logistic reg (words) | 0.41 | 0.56 | 0.95 | **0.81** (picked) |
| logistic reg (chars) | 0.38 | 0.56 | 0.96 | 0.90 |
| linear svm (chars) | 0.36 | 0.54 | 0.97 | 0.91 |

**v1 → v2 on the real test phone: F1 0.56 → 0.81** (precision 0.41 → 0.69, recall 0.89 → 0.98).

what i learned:

- **v1's 0.88 was way too optimistic.** on real texts it scores about 0.55. it caught most scams but flagged more than half of normal bank and telco texts as scams. my made-up texts were too clean.
- **real data helps a lot**, and the gains hold up: if i also throw out test texts that are just *similar* to a training text (not only exact copies), v2 still scores 0.73 vs v1's 0.46.
- **"real PH only" looks best (0.97) but it's a trap.** the real datasets only have texts from companies and spammers, nobody shares their personal chats. so a model trained only on them thinks *every* casual tagalog text is a scam: on my hand-written texts like "Ma, pauwi na ako" it scores just ~0.6. a scam detector that flags your mom is useless. that's why v2 keeps the english data and my texts (they're full of normal personal chats).
- **i picked the model without peeking at the test phone.** i used cross validation on the training data (real + hand-written) and it chose logistic reg (words). the char models would have scored ~0.90 on the test phone, but switching after seeing that would be cheating, and the cross validation scores were basically tied. the real fix is more real personal texts, so cross validation can tell the models apart.
- **most v2 mistakes are bank promos flagged as scams** ("BDO Travel Sale", "buy now pay later"). the english UCI data calls all marketing "spam", which clashes with the PH labels where real bank promos are ok. the scams it misses are mostly ones that sound like real promos or have no link.

the saved model is logistic regression on word n-grams, trained on UCI + my texts (x20) + real PH train (x2), **not** on the test phone. run `train.py --v1` for the old v1 experiment.

## honest limits

- no real personal texts. the "ok" side of the real data is all companies. this is the biggest gap.
- the test phone is just one person (from manila, uses BDO a lot), so the score could be different for someone else's phone.
- the dataset labels aren't perfect: a few "spam" texts are really just ads (like a telco welcome text), so a bit of the error is label noise.
- it doesn't know who sent the text. "ma, pa-load" from your actual mom is fine, from a random number it's a scam. the model only sees the words.

next ideas: get real (anonymized) personal texts so the "ok" side isn't only companies, fix the UCI marketing-vs-scam label clash, try a filipino transformer like roberta-tagalog, add the sender as a feature.

## v1 (old): hand-written texts only

the first version asked: does a model trained on english spam (UCI, 5,574 texts from the uk in 2011) catch filipino scams? scores are 5-fold cross validation on my 122 hand-written PH texts.

| model | english only | PH only | english + PH | english + PH (PH weighted x20) |
|---|---|---|---|---|
| naive bayes (words) | 0.43 | 0.86 | 0.71 | 0.78 |
| logistic reg (words) | 0.51 | 0.88 | 0.80 | 0.87 |
| logistic reg (chars) | 0.52 | 0.90 | 0.85 | 0.88 |
| linear svm (chars) | 0.39 | 0.91 | 0.84 | 0.83 |

english-only fails on filipino texts (domain shift), and weighting the few PH texts up keeps them from getting drowned out. both lessons held up in v2. the 0.88 did not.

## data

- `data/uci/`: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Almeida & Hidalgo, UCI ML Repository (CC BY 4.0)
- `data/ph_sms.tsv`: filipino / taglish texts written for this project. all links, numbers and names in it are made up.
- real PH texts: the three kaggle datasets above, downloaded by `get_data.py` into `data/real/`. they're not in this repo (they're other people's inboxes, and one license is non-commercial share-alike). thanks to bwandowando, onzero0 and scott lee chua for sharing them.
