# Binary Classification and Housing Price Prediction

Two ML projects: binary classification and California housing price regression, with vectorized implementations, reports, and visualizations.

---

## 📁 Project Structure

```
ml_project/
│
├── binary_class/
│   ├── non_vectorized_classification.ipynb   # Logistic regression (loop-based)
│   ├── report_binary_class.ipynb             # Report & comparison
│   └── *.png                                 # Plots (loss, accuracy)
│
└── per_housing_prices/
    ├── housing_prices.ipynb                  # Linear regression (non-vectorized)
    ├── housing_prices_vectorized.ipynb       # Linear regression (vectorized)
    ├── report_pred_prices.ipynb              # Report & comparison
    └── *.png                                 # Plots (loss, MSE)
```

---

## 🔹 Project 1 — Binary Classification (Logistic Regression)

Implements logistic regression from scratch using two approaches:

- **Non-vectorized**: Loop-based gradient descent — training time: `6.29s`
- **Vectorized**: Array-based gradient descent — training time: `470ms`

**Results:**
- Loss: `0.450`
- Accuracy: `0.788`
- Both implementations produce identical results; vectorized is ~13× faster.

---

## 🔹 Project 2 — Housing Price Prediction (Linear Regression)

Implements linear regression on the California housing dataset using two approaches:

- **Non-vectorized**: Loop-based — training time: `24.5s` (500 iterations)
- **Vectorized**: Array-based — training time: `203ms` (500 iterations)

**Results:**
- Both implementations yield nearly identical loss values and prediction plots on validation and test sets.
- Vectorized is ~120× faster.

---

## ⚙️ Technologies

- Python 3.11
- NumPy
- Matplotlib
- Jupyter Notebook

---

## 💡 Key Takeaway

Vectorization dramatically reduces training time without affecting model accuracy. Using NumPy array operations instead of Python loops is a fundamental optimization in machine learning implementations.
