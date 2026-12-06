# huli ka

*huli ka* = "gotcha". a scam text detector for the philippines.

spots scam texts, the kind filipinos actually get: gcash "wrong send", fake j&t parcels, "ma nasira phone ko pa-load", part time jobs that pay 3k a day, online casino bonuses. works on english, tagalog and taglish.

```
$ .venv/bin/python predict.py "Kuya pa-load naman 300 dito sa bagong number ko, nasira phone ko"
SCAM        94%  Kuya pa-load naman 300 dito sa bagong number ko, nasira phone ko

$ .venv/bin/python predict.py "Pre, ml tayo mamaya? 9pm"
looks ok     1%  Pre, ml tayo mamaya? 9pm
```

## run it

```
bash run.sh                    # sets everything up the first time, then type texts to check
bash run.sh "your text here"   # check one text
```

or by hand:

```
python3 -m venv .venv
.venv/bin/pip install scikit-learn pandas numpy

.venv/bin/python train.py      # runs the experiment and saves model.pkl
.venv/bin/python predict.py    # type texts and see what it thinks
```

## the experiment

the big public sms spam dataset (UCI, 5,574 texts) is english and from the uk in 2011. filipino scams look nothing like that. so the question is: **does a model trained on english spam catch filipino scams, and what fixes it?**

score = F1 on the scam class (balances catching scams vs flagging normal texts). PH numbers are 5-fold cross validation.

| model | english only | PH only | english + PH | english + PH (PH weighted x20) |
|---|---|---|---|---|
| naive bayes (words) | 0.43 | 0.86 | 0.71 | 0.78 |
| logistic reg (words) | 0.51 | 0.88 | 0.80 | 0.87 |
| **logistic reg (chars)** | 0.52 | 0.90 | 0.85 | **0.88** |
| linear svm (chars) | 0.39 | 0.91 | 0.84 | 0.83 |

what i learned:

- **english-only models basically fail on PH texts** (F1 around 0.4–0.5). they've never seen "gcash", "pa-load" or "ayuda". this is domain shift.
- **just dumping english + PH data together makes it worse than PH alone**, because 5.5k english texts drown out ~100 filipino ones.
- **weighting the PH texts higher fixes most of that**, and you keep the english data's general spam knowledge (links, "free", "winner").
- **character n-grams beat word n-grams** on taglish. they handle typos, "pa-send" vs "pasend", and sketchy links like `gcash-claim-ph.top`.

the saved model is logistic regression on char n-grams, trained on everything with PH weighted x20.

## honest limits

- the PH set is small (122 texts, 61 scam / 61 ok) and i wrote them myself based on real scam patterns, so the PH scores are probably optimistic. real texts would be messier.
- it doesn't know who sent the text. "ma, pa-load" from your actual mom is fine, from a random number it's a scam. the model only sees the words.
- legit bank and otp texts can look scammy. it mostly gets them right, but not always.

next ideas: get real reported scam texts (kaggle has a PH spam dataset), try a filipino transformer like roberta-tagalog, add the sender number as a feature.

## data

- `data/uci/`: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Almeida & Hidalgo, UCI ML Repository (CC BY 4.0)
- `data/ph_sms.tsv`: filipino / taglish texts written for this project. all links, numbers and names in it are made up.
