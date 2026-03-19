# 📈 Google Stock Price Prediction using LSTM

A deep learning project that predicts Google's stock price using a **Long Short-Term Memory (LSTM)** neural network — built end-to-end from data preprocessing to model evaluation and result visualization.

> 🧠 **Model:** 4-Layer Stacked LSTM with Dropout regularization  
> 📊 **Dataset:** Google Stock Price (2012–2016 train | Jan 2017 test)  
> 🏆 **Result:** Prediction error as low as **0.15%** on individual trading days  

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.8 |
| Deep Learning | TensorFlow 2.19, Keras |
| Data Processing | NumPy 2.0, Pandas 2.2 |
| Visualization | Matplotlib |
| Preprocessing | Scikit-learn (MinMaxScaler) |
| Dataset | KaggleHub (`rahulsah06/gooogle-stock-price`) |
| Environment | Google Colab (GPU: T4) |

---

## 🧠 Model Architecture

```
Input Shape: (60 timesteps, 1 feature)
│
├── LSTM Layer 1  →  50 units, return_sequences=True
├── Dropout(0.2)
│
├── LSTM Layer 2  →  50 units, return_sequences=True
├── Dropout(0.2)
│
├── LSTM Layer 3  →  50 units, return_sequences=True
├── Dropout(0.2)
│
├── LSTM Layer 4  →  50 units, return_sequences=False
├── Dropout(0.2)
│
└── Dense(1)  →  Output: next day's predicted price
```

**Training Configuration:**
- Optimizer: Adam
- Loss Function: Mean Squared Error (MSE)
- Epochs: up to 100 (with Early Stopping)
- Batch Size: 32
- Validation Split: 10%
- Callbacks: `EarlyStopping(patience=20)`, `ReduceLROnPlateau(factor=0.5)`

**Best epoch reached:** Epoch 13 (restored by EarlyStopping)  
**Final Training Loss:** 0.003551  
**Final Validation Loss:** 0.003224

---

## 📂 Project Structure

```
Google-Stock-Price-Prediction-LSTM/
│
├── Stock_Price_Prediction.ipynb    ← Main notebook (run this)
├── stock_prediction_result.png     ← Actual vs Predicted chart
├── training_loss.png               ← Loss curve during training
├── lstm_stock_model.h5             ← Saved trained model
├── requirements.txt                ← Dependencies
└── README.md                       ← You are here
```

---

## ▶️ How to Run

### Option 1 — Kaggle (Recommended)
1. Go to [kaggle.com](https://kaggle.com) → **Create → Notebook**
2. Click **File → Import Notebook** → upload `Stock_Price_Prediction.ipynb`
3. Click **Add Data** → search `gooogle-stock-price` by rahulsah06
4. Click **Run All**

### Option 2 — Google Colab
1. Open [colab.research.google.com](https://colab.research.google.com)
2. Upload the `.ipynb` file
3. Run the `kagglehub` cell to auto-download the dataset
4. Run all cells top to bottom

### Option 3 — Local Machine
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/Google-Stock-Price-Prediction-LSTM.git
cd Google-Stock-Price-Prediction-LSTM

# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter notebook Stock_Price_Prediction.ipynb
```

---

## 📦 Requirements

```
numpy>=2.0
pandas>=2.2
matplotlib
scikit-learn
tensorflow>=2.19
keras
kagglehub
jupyter
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 🔍 How It Works

### 1. Data Loading
Downloaded directly from Kaggle using `kagglehub`. The dataset contains Google's daily stock prices (Open, High, Low, Close, Volume) from **January 2012 to January 2017**.

### 2. Feature Scaling
Raw stock prices (~$500–$1200) are normalized to [0, 1] using `MinMaxScaler`. This is critical because LSTM's sigmoid/tanh activations work best with small input values.

### 3. Sequence Creation (Timesteps)
The model looks at the **past 60 trading days** (~3 months) to predict the **next day's Open price**. This creates overlapping windows:
```
X = [day1 ... day60]  →  y = day61
X = [day2 ... day61]  →  y = day62
...and so on
```

### 4. LSTM Model
Four stacked LSTM layers learn increasingly abstract patterns from the price sequence. `Dropout(0.2)` after each layer prevents overfitting by randomly disabling 20% of neurons during training.

### 5. Prediction & Inverse Scaling
Predictions are made on January 2017 test data and inverse-transformed back to USD values using the same scaler fitted on training data (no data leakage).

---

## 📈 Key Findings

- The model successfully captured the **upward trend** in Google's stock price throughout January 2017
- Predictions were most accurate at the **start and end** of the month (error < 1%)
- The model slightly **underestimated volatility** during rapid price surges (days 15–17), a common limitation of LSTM on short test windows
- Training and validation loss converged closely (0.003551 vs 0.003224), indicating **no overfitting**

---

## 🧠 What I Learned

- **Why LSTM over RNN:** LSTM's memory cells solve the vanishing gradient problem, making it far better for long sequences like stock prices where patterns from weeks ago matter today.
- **Feature scaling is non-negotiable:** Without MinMaxScaler, the model trained poorly due to exploding gradients from large raw price values.
- **Timesteps as a hyperparameter:** A 60-day lookback window captures ~3 months of market behavior — enough to detect short-term trends without introducing too much noise.
- **Dropout prevents overfitting:** Without Dropout layers, the model memorized training data but failed on test data — the validation loss diverged from training loss.
- **MAPE is the most interpretable metric:** A 2% MAPE means the model is off by $2 per $100 of stock value — easy to explain to non-technical stakeholders.
- **EarlyStopping with restore_best_weights:** Training doesn't always improve monotonically. Restoring the best epoch's weights (epoch 13) gave better results than taking the final epoch.

---

## 🚀 Future Improvements

- [ ] Add more input features: High, Low, Close, Volume (multi-variate LSTM)
- [ ] Compare with GRU (Gated Recurrent Unit) architecture
- [ ] Implement Bidirectional LSTM
- [ ] Add financial news sentiment as an additional feature
- [ ] Extend to multi-step forecasting (predict next 5 or 30 days)
- [ ] Deploy as a web app using Streamlit or Flask

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🤝 Connect

If you found this project useful, feel free to ⭐ star the repository and connect!

www.linkedin.com/in/mohammad-naeem-18708227b
