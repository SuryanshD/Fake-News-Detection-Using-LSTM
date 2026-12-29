# Fake news detection with a bidirectional LSTM

*Built in May 2024 as a university project; tidied up in December 2026 (README, pinned requirements,
licence). The notebook and its recorded outputs are unchanged.*

A Jupyter notebook that classifies news articles as real or fake. It tokenises the article text and
trains a two-layer bidirectional LSTM in TensorFlow/Keras on the ISOT Fake News dataset.

## Data

The [ISOT Fake News dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
from the University of Victoria (also mirrored on Kaggle as "Fake and real news dataset"). It has
two files:

| File | Articles | Source |
|---|---|---|
| `True.csv` | 21,417 | Reuters.com, mostly 2016–2017 |
| `Fake.csv` | 23,481 | sites flagged as unreliable by Politifact and Wikipedia |

The dataset isn't included in this repo. Download it from the ISOT page and put `Fake.csv` and
`True.csv` next to the notebook. If you use it, the dataset's authors ask you to cite:

> Ahmed H, Traore I, Saad S. "Detecting opinion spams and fake news using text classification",
> *Journal of Security and Privacy*, 1(1), Wiley, 2018.

## What the notebook does

1. Labels fake articles `0` and real ones `1`, holds back the last 10 of each for manual testing,
   then merges and shuffles the rest (44,878 articles). Only the article `text` is used.
2. Splits 80/20 into train and test (`train_test_split`, `random_state=42`).
3. Tokenises with a 5,000-word vocabulary and pads or truncates each article to 100 tokens.
4. Model: `Embedding(5000, 64)` → `Bidirectional(LSTM(64, return_sequences=True))` →
   `Bidirectional(LSTM(32))` → `Dense(64, relu)` → `Dense(1, sigmoid)`, trained for 10 epochs with
   Adam and binary cross-entropy.
5. Ends with an interactive loop that classifies a headline you type in.

The data loading and 10-row manual-testing holdout follow a common pattern from public fake-news
tutorials. The bidirectional LSTM model is this project's own.

## Results

These are the outputs recorded in the notebook from the original 2024 run. The "validation"
set is the 20% held-out split above, which is also the only test set.

| Epoch | Train accuracy | Validation accuracy |
|---|---|---|
| 1 | 0.9686 | 0.9846 |
| 2 | 0.9926 | 0.9892 |
| 5 | 0.9980 | 0.9880 |
| 10 | 0.9992 | **0.9883** |

Validation accuracy stays between 0.981 and 0.989 across all 10 epochs, while validation loss rises
after epoch 2 (0.041 → 0.055), a sign of overfitting.

### Re-run in December 2026

To check the notebook still works, I re-ran it unchanged (except the final interactive cell) on a
fresh download of the ISOT data, with the pinned versions in `requirements.txt` (TensorFlow 2.22.1,
Python 3.12, CPU). All cells ran without errors. The only notice was a Keras deprecation warning
for `Embedding(input_length=...)`, which is harmless.

| Epoch | Train accuracy | Validation accuracy |
|---|---|---|
| 1 | 0.9590 | 0.9848 |
| 2 | 0.9889 | 0.9615 |
| 5 | 0.9968 | 0.9884 |
| 10 | 0.9987 | **0.9895** |

That's in line with the 2024 run (0.9883). The numbers move a little between runs: the articles are
shuffled without a fixed seed before the split, and model training isn't seeded either.

### Caveat: this dataset is easy for the wrong reasons

Almost every real article in ISOT comes from Reuters and starts with a dateline such as
"WASHINGTON (Reuters) -". In the downloaded files, **99.2% of `True.csv` articles contain
"(Reuters)", against 0.04% of `Fake.csv` articles** (checked in December 2026). A model can score
highly by learning that marker and the source's style rather than whether a claim is true. High accuracy here doesn't mean the model
would catch fake news from other sources. A fairer test would strip the dateline, or evaluate on a
different dataset.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put Fake.csv and True.csv in this folder, then:
jupyter notebook "Fake News Detection.ipynb"
```

`requirements.txt` pins the versions the notebook was re-checked with in December 2026. The original
run used Python 3.10 and TensorFlow 2.x; its exact package versions weren't recorded.

## License

Code: [MIT](LICENSE). The ISOT dataset has its own terms; see its page above.
