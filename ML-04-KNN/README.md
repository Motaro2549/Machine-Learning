# ML-04-KNN: Household Electricity Use Classification

This project studies **K-Nearest Neighbors (KNN)** for classifying hourly household electricity use as **Low**, **Medium**, or **High**. It uses the [UCI household electric power consumption dataset on Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set). Measurements are from one household in France and were recorded once per minute.

## Workflow

![KNN electricity classification workflow](figures/workflow.png)

1. Read the semicolon-separated minute data and parse timestamps; ? and blank cells are treated as missing.
2. Aggregate measurements into hourly means. Retain an hour when at least 45 active-power readings are present.
3. Split retained hours in time order: first 60% for training, next 20% for validation, final 20% for testing.
4. Create three usage classes from the training period's one-third and two-third quantiles of hourly active power.
5. Use reactive power, voltage, sub-meter readings, and cyclic time features as inputs. Active power defines the class and is excluded from model inputs.
6. Fit median imputation and standardization on training data only. Compare K = 5, 11, 21, and 31 using validation macro-F1, then select the best K.
7. Evaluate the selected model once on the later test period and save scores, predictions, and a confusion matrix.

## Data and method

| Item | Description |
| --- | --- |
| Target | Three relative usage bands (Low, Medium, High), defined by training-period terciles of hourly active power (kW) |
| Inputs | Reactive power, voltage, sub-meter readings 1–3, hour sine/cosine, weekday sine/cosine |
| Hourly filter | At least 45 observed active-power minute values per hour |
| Split | Chronological 60% / 20% / 20%; no random shuffle |
| KNN | Euclidean distance, distance-weighted voting; K selected by validation macro-F1 |
| Metrics | Accuracy, macro precision, macro recall, macro-F1, per-class scores and confusion matrix |

The dataset has no user-behavior labels. The three classes are defined for this experiment, so Low and High are relative to this household's training-period power distribution. This is a single-household classification exercise, not identification of a person, appliance, or cause of consumption. It classifies an hour using measurements from that same hour; it does not forecast future consumption.

## Run the project

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies and run:

```bash
python -m pip install -r requirements.txt
python run_knn.py
```

On its first run, the script attempts to download the public Kaggle dataset ZIP. If Kaggle does not allow direct download, download the ZIP from the link above and place it in data/, or provide its path:

```bash
python run_knn.py --data path/to/household_power_consumption.zip
```

The ZIP should contain household_power_consumption.txt. The dataset is excluded from Git because it is a large third-party file. You can also pass the TXT directly using --data.

## Files

```text
ML-04-KNN/
|-- README.md
|-- run_knn.py
|-- requirements.txt
|-- .gitignore
|-- figures/       # Workflow and generated charts
|-- results/       # Generated CSV metrics and predictions
`-- data/          # Local dataset, ignored by Git
```

Generated results include summary.csv, k_validation_scores.csv, classification_report.csv, confusion_matrix.csv, and test_predictions.csv.

## Experiment result

With the dataset used for this run, K = 21 was selected from the validation period. The final model was scored on the 6,831-hour later test period.

| Test metric | Score |
| --- | ---: |
| Accuracy | 72.08% |
| Macro precision | 73.34% |
| Macro recall | 74.92% |
| Macro-F1 | 72.64% |

The training-derived cut points were 0.392 kW and 1.405 kW. The Medium class was hardest to identify (F1 = 61.31%), suggesting overlap between adjacent usage bands. These scores describe this split and single-household dataset; they should not be generalized to other homes without testing. See results/summary.csv and results/k_validation_scores.csv for recorded values and the K comparison.
