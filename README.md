# Project 07: "Ford F150 Pickup 4WD" -> Pickup? Naive Bayes Text Classification

This project uses Naive Bayes text classification to predict a vehicle's body type (Car, Pickup, SUV, Van or Special Purpose) from its name alone (make + model). It also shows how a random train/test split gives a misleadingly high score when the same names repeat. This is **Project 7 of 15** in my Machine Learning portfolio, which uses one dataset throughout.

![Random vs group split](results/figures/chart5_random_vs_group_split.png)

## 1. Project Overview

| | |
|---|---|
| **Question** | Can the vehicle's name alone tell whether it is a Car, Pickup, SUV, Van or Special Purpose vehicle? |
| **Input** | One text column: `make + " " + model`, e.g. "Ford F150 Pickup 4WD". No numeric features. |
| **Target** | `body_group` (5 groups from `VClass`) |
| **Models** | DummyClassifier, CountVectorizer (word 1-2-grams) + MultinomialNB, CountVectorizer (char 2-4-grams) + MultinomialNB, best representation + ComplementNB |
| **Metrics** | Accuracy, macro-F1, confusion matrix, top tokens per class, error examples |
| **Tools** | Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook |
| **Notebook** | [`notebooks/07_naive_bayes_model_name_text.ipynb`](notebooks/07_naive_bayes_model_name_text.ipynb) |

## 2. Dataset

- **Source:** U.S. EPA and U.S. DOE, [FuelEconomy.gov](https://www.fueleconomy.gov/feg/download.shtml)
- **File:** `vehicles.csv.zip`, downloaded on 28 Nov 2026 (50,744 rows x 84 columns)
- **Used here:** all 49,893 vehicles (every fuel type), model years 1984-2026. 2027 is excluded because it is incomplete.
- **Target mapping** (from `VClass`):

  | If `VClass` contains... | body_group | Share |
  |---|---|---|
  | "pickup" | Pickup | 13.9% |
  | "sport utility" | SUV | 19.4% |
  | "van" (incl. "Minivan") | Van | 4.8% |
  | "special purpose" | Special Purpose | 5.1% |
  | anything else (cars, station wagons, two-seaters) | Car | 56.7% |

- **License:** public domain (U.S. government data). This project is not endorsed by EPA or DOE.

The full dataset is not stored in this repository. Download it with `python src/download_data.py`. A 500-row sample is included in `data/sample/`. See [`data/README.md`](data/README.md).

## 3. Key Concepts (in simple words)

| Concept | What it means |
|---|---|
| **Bag-of-words** | Each name is turned into word counts; the word order is forgotten. "Ford F150 Pickup 4WD" -> ford = 1, f150 = 1, pickup = 1, 4wd = 1. |
| **Word n-grams** | Single words (unigrams) and pairs of neighbouring words (bigrams), e.g. "pickup 4wd". |
| **Character n-grams** | Pieces of 2-4 characters inside words, e.g. "pic", "ick", "cku". They can match parts of unknown words. |
| **Naive Bayes** | Learns, by counting, how likely each word is in each class. For a new name, it combines the word probabilities with Bayes' theorem and picks the most probable class. |
| **"Naive" assumption** | All words are treated as **independent** given the class (e.g. "pickup" and "4wd" count as separate clues). This is not really true, but it makes the model simple and fast, and it works well for text. |
| **MultinomialNB / ComplementNB** | MultinomialNB models word counts per class. ComplementNB learns from all *other* classes and is designed for unbalanced data. |
| **Laplace smoothing (alpha)** | Adds alpha to every word count, so a word never seen in a class does not get probability 0 (which would make the whole class impossible). alpha = 1 is classic Laplace smoothing; a smaller alpha trusts the counts more. |
| **Group split** | `GroupShuffleSplit` on `baseModel` (80/20, `random_state=42`): all versions of a car model stay on the same side, so the test contains only names of unseen car models. |
| **Macro-F1** | The F1 of each class, averaged with equal weight, so small classes (Van, Special Purpose) count as much as Car. |

## 4. Steps

1. **Load** the data and keep model years 1984-2026.
2. **Build the text input** `make + " " + model`.
3. **Create the target** `body_group` and check the class balance.
4. **Split** by `baseModel`: 40,435 training names and 9,458 test names. Only 0.6% of the test names appear exactly in training.
5. **Choose alpha** (0.01, 0.1, 0.5, 1.0) for word and character n-grams with 5-fold group cross-validation on the training data (macro-F1).
6. **Try ComplementNB** with the best representation.
7. **Evaluate** all models once on the test set.
8. **Inspect** the confusion matrix, the top 10 tokens per class, and 10 wrong predictions.
9. **Leakage experiment:** repeat with a random `train_test_split` and compare.

## 5. A Note on Leakage

Model names contain words such as **"4WD", "Pickup" or "Van"**. **In this project that is not cheating**: it is the real signal, because the question *is* whether the name reveals the type.

The real leakage danger here is **repeated names**. The same name (e.g. "Ford F150 Pickup 2WD") appears in many model years. With a random split, one copy can be in training and another in test, so the model only has to remember the name:

| Split | Test names also in training | Accuracy | Macro-F1 |
|---|---|---|---|
| Random split | **96.9%** | 0.971 | 0.935 |
| **Group split (baseModel)** | **0.6%** | **0.727** | **0.640** |

The random split makes the model look **24 percentage points better** than it really is on new vehicles.

## 6. Results

### Choosing alpha (5-fold group CV macro-F1, training data)

| alpha | Word n-grams (1-2) | Char n-grams (2-4) |
|---|---|---|
| 0.01 | 0.612 | 0.601 |
| 0.1 | 0.634 | **0.605** |
| 0.5 | 0.635 | 0.570 |
| 1.0 | **0.639** | 0.562 |

![Alpha comparison](results/figures/chart2_alpha_comparison.png)

ComplementNB with word n-grams scored 0.569-0.572 for all alphas (best: alpha = 1.0).

### Test results (group split, 9,458 names of unseen car models)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Dummy (always "Car") | 0.549 | 0.142 |
| **Word n-grams + MultinomialNB (alpha = 1.0)** | **0.727** | **0.640** |
| Char n-grams + MultinomialNB (alpha = 0.1) | 0.685 | 0.578 |
| Word n-grams + ComplementNB (alpha = 1.0) | 0.674 | 0.587 |

![Confusion matrix](results/figures/chart4_confusion_matrix.png)

| Class | Recall | Main confusion |
|---|---|---|
| Van | 96% | almost none |
| Pickup | 85% | 205 called Special Purpose |
| Car | 79% | 711 called SUV |
| SUV | 36% | 516 called Car, 375 called Pickup |
| Special Purpose | 33% | 207 called Pickup |

### Top tokens per class (word model)

| Class | Most typical tokens |
|---|---|
| Car | 911, porsche, carrera, civic, honda civic, bmw, coupe, cooper |
| SUV | rover, santa fe, yukon, gmc yukon, highlander, ford escape, land rover |
| Pickup | pickup 2wd, pickup, pickup 4wd, f150, ford f150, ram 1500, tacoma, truck 2wd |
| Van | passenger, ford e150, econoline, 2wd passenger, g10, g15 |
| Special Purpose | chassis 2wd, s10 blazer, s15 jimmy, sidekick, transit connect, cherokee wagoneer |

SUV names rarely contain a type word. Special Purpose mixes old SUVs (EPA classed SUVs as Special Purpose before 1999), chassis cabs and small vans.

### Examples of wrong predictions

| Name | True | Predicted | Likely reason |
|---|---|---|---|
| Porsche Cayenne | SUV | Car | "porsche" is a strong Car word; "cayenne" was not seen in training |
| Mazda Tribute 2WD | SUV | Pickup | "2wd" is a typical pickup token |
| Rivian R1S All-Terrain Dual Large Plus (20in) | SUV | Pickup | shares words with the Rivian R1T pickup |
| Ram C/V Tradesman | Van | Pickup | "ram" is a strong pickup brand; the C/V is a cargo minivan |
| Buick Coachbuilder Wagon | Special Purpose | Car | "wagon" usually means a station wagon |

All 10 examples, with explanations, are in the notebook.

## 7. Key Findings

1. **The name alone classifies about 73% of unseen car models correctly** (macro-F1 0.640 vs 0.142 for the Dummy).
2. **A random split is misleading:** 97% accuracy, because 96.9% of the test names were already in training. The honest group-split result is 73%.
3. **Word n-grams beat character n-grams, and MultinomialNB beats ComplementNB** here. The best smoothing was alpha = 1.0 (Laplace) for words.
4. **Vans and pickups are easy** (96% and 85% recall), because their names contain type words. **SUVs and Special Purpose vehicles are hard** (36% and 33%), because their names usually don't.

## 8. Conclusion

- Naive Bayes is a simple, very fast text classifier that learned clear clue words.
- The most important lesson is about **evaluation**: when the same names repeat, only a group split shows the real performance on new vehicles.
- **Limitations:**
  - names without a type word (most SUVs) are hard to classify from text alone;
  - the Special Purpose class is a mix of different vehicle kinds;
  - Naive Bayes ignores word order and treats words as independent;
  - the results come from one train/test split.
- **Next:** Project 08, a decision tree for the U.S. Gas Guzzler Tax.

## 9. How to Run

### Option A: VS Code (on your computer)

```bash
git clone https://github.com/ehsanaiverse/ml-project-07-naive-bayes-model-name-text.git
cd ml-project-07-naive-bayes-model-name-text
python -m venv .venv
.venv\Scripts\activate            # on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
```

Then open `notebooks/07_naive_bayes_model_name_text.ipynb` in VS Code (with the Python and Jupyter extensions installed), select the `.venv` kernel, and click **Run All**.

### Option B: Google Colab

1. In Colab, choose **File -> Open notebook -> GitHub** and open `notebooks/07_naive_bayes_model_name_text.ipynb` from this repository.
2. Insert a new code cell at the very top, paste the following, and run it:

```
!git clone https://github.com/ehsanaiverse/ml-project-07-naive-bayes-model-name-text.git
%cd ml-project-07-naive-bayes-model-name-text
!python src/download_data.py
%cd notebooks
```

3. Choose **Runtime -> Run all**. No GPU is needed.

**Quick test without downloading:** set `USE_SAMPLE = True` in Step 2 of the notebook to use the 500-row sample. The results will be rough, because the sample is small.

## Repository Structure

```
ml-project-07-naive-bayes-model-name-text/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 07_naive_bayes_model_name_text.ipynb
├── src/
│   └── download_data.py
├── data/
│   ├── README.md
│   ├── raw/                         # full dataset goes here (not uploaded to GitHub)
│   └── sample/
│       └── vehicles_sample_500.csv
└── results/
    └── figures/                     # the 5 charts
```

## Attribution

Data: U.S. EPA / U.S. DOE, FuelEconomy.gov (public domain).
Author: Ehsan Ullah, BS Artificial Intelligence, Machine Learning course project, 2026.
