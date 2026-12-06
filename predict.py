"""Check if a text looks like a scam.

    .venv/bin/python predict.py "Congrats! You won P50,000, claim at bit.ly/xyz"
    .venv/bin/python predict.py          # type messages one by one
"""
import os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "model.pkl"), "rb") as f:
    model = pickle.load(f)["model"]


def check(text):
    p = model.predict_proba([text])[0][1]
    verdict = "SCAM" if p >= 0.5 else "looks ok"
    print(f"{verdict:9} {p:5.0%}  {text}")


if len(sys.argv) > 1:
    check(" ".join(sys.argv[1:]))
else:
    print("type a text message (ctrl+c to quit)")
    while True:
        try:
            check(input("> "))
        except (KeyboardInterrupt, EOFError):
            break
