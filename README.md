# Customer Churn Prediction with an ANN

An artificial neural network that predicts whether a bank customer will leave (churn). It is trained on the **Churn Modelling** dataset and deployed as a **Streamlit** web app.

🔗 **Live demo:** https://annchurnpredictionmodel.streamlit.app/

---

## Repository contents

| File | Purpose |
|---|---|
| `ANNChurnPredictionModel.ipynb` | Preprocessing, training, saving the model and encoders, TensorBoard |
| `prediction.ipynb` | Loads the saved artifacts and predicts on a single customer |
| `app.py` | Streamlit web app |
| `Churn_Modelling.csv` | Dataset (10,000 customers) |
| `model.h5` | Trained Keras model |
| `scalar.pkl` | Fitted `StandardScaler` |
| `label_encoder_gender.pkl` | Fitted `LabelEncoder` for Gender |
| `onehot_encoder_geo.pkl` | Fitted `OneHotEncoder` for Geography |
| `logs/` | TensorBoard training logs |
| `requirements.txt` | Dependencies |

---

## Dataset

The dataset is `Churn_Modelling.csv`: 10,000 bank customers with the target column `Exited` (1 means the customer left the bank).

- **Class balance:** 20.4% churned, 79.6% stayed
- **Geography:** France 5,014 · Germany 2,509 · Spain 2,477

| Feature | Type |
|---|---|
| CreditScore, Age, Tenure, Balance, NumOfProducts, EstimatedSalary | Numeric |
| HasCrCard, IsActiveMember | Binary |
| Gender | Categorical → label-encoded |
| Geography | Categorical → one-hot encoded (3 columns) |

`RowNumber`, `CustomerId` and `Surname` are dropped because they are identifiers with no predictive value.

---

## Preprocessing pipeline

```
raw row → drop IDs → LabelEncode(Gender) → OneHot(Geography) → StandardScaler → 12 features → model
```

The encoders and scaler are fitted on the training data and pickled, so the app applies exactly the same transformations at inference time.

---

## Model

```
Dense(64, relu) → Dense(32, relu) → Dense(1, sigmoid)
```

| Layer | Output | Params |
|---|---|---|
| Dense | 64 | 832 |
| Dense | 32 | 2,080 |
| Dense | 1 | 33 |
| **Total** | | **2,945** |

**Training setup**

- Optimizer: Adam (lr = 0.01)
- Loss: binary cross-entropy
- Split: 80/20 train/test (`random_state=42`)
- Up to 100 epochs, with `EarlyStopping` on `val_loss` (patience 5, restoring the best weights)
- `TensorBoard` callback for loss and accuracy curves and weight histograms

## Results

Training stopped early at epoch 19. The best weights, from epoch 14, were restored.

| Metric | Value |
|---|---|
| Validation accuracy | **86.5%** |
| Validation loss | 0.338 |
| Baseline (always predict "stays") | 79.6% |

Outputs > 0.5 are classified as **likely to churn**.

---

## Getting started

```bash
git clone https://github.com/subediishan/ANNChurnPrediction.git
cd ANNChurnPrediction

python -m venv venv
# Windows: venv\Scripts\activate    Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501, enter a customer's details, and the app shows the churn probability and a verdict.

### View the training logs

```bash
tensorboard --logdir logs/
```

### Retrain

Run `ANNChurnPredictionModel.ipynb` from top to bottom. It regenerates `model.h5` and all three `.pkl` files.

---

## Limitations

- **Imbalanced classes.** With only about 20% churners, accuracy overstates performance. Precision, recall and F1 on the churn class would be more informative.
- **No separate validation set.** The test set doubles as the early-stopping validation set, so the reported accuracy is slightly optimistic.
- **Model saved as legacy `.h5`.** Newer Keras versions recommend the `.keras` format.

## Future work

- [ ] Report precision, recall, F1 and a confusion matrix
- [ ] Handle class imbalance with class weights or threshold tuning
- [ ] Use a proper train/val/test split
- [ ] Compare against logistic regression and gradient boosting baselines

## Tech stack

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Streamlit · TensorBoard
