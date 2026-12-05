# 🌧️ India Rainfall Prediction & AI Analytics (ML + DL + RAG + ADK)
---
An end-to-end Indian rainfall forecasting and weather analytics platform built with **Streamlit**. It combines classical Machine Learning (**Random Forest**), Deep Learning (**PyTorch/Keras GRU**), a local **TF-IDF RAG** knowledge base, live weather telemetry (**Open-Meteo**), and a **Gemini AI Assistant** powered by function calling and **Google ADK Search**.
---
## 💫 Key Features
**🤖 Natural Language AI Assistant:** Powered by `google-genai` (`gemini-3.5-flash`) with 7 custom Python tools to query historical trends, run ML/DL forecasts, compare models, fetch live weather, and search external IMD updates without hallucinating numbers.
* **🌲 Machine Learning (Random Forest):** Predicts monthly rainfall for any Indian weather station, target year, and month using encoded geographical and seasonal features.
* **🧠 Deep Learning (PyTorch/Keras GRU):** Forecasts the next month's rainfall from a 6-month historical sequence using cyclical month encodings and leakage-free historical climatology.
* **📚 Local TF-IDF RAG:** Indexes project documentation, auto-generated state climate profiles, and custom `.txt`/`.md` files from `knowledge_base/` for fast cosine-similarity retrieval.
* **📡 Live Weather & 7-Day Forecast:** Integrates the free **Open-Meteo API** (with automatic city geocoding) to display real-time temperature, humidity, precipitation, wind speed, and a 7-day rainfall bar chart.
* **🌐 Google ADK Search Fallback:** Uses a dedicated **Google ADK** `Agent` with `google_search` to fetch live IMD weather alerts and external data when local records are missing or flagged as low confidence.
---

# 📊 Model Evaluation Comparison

| Model | MAE (mm) | $R^2$ Score | Evaluation Split |
| :--- | :---: | :---: | :--- |
| **Random Forest (ML)** | 56.86 | 0.766 | Random 75/25 split (2021–2025) |
| **PyTorch/Keras GRU (DL)** | 88.01 | 0.358 | Strict chronological split (2025 unseen test year) |
| **Historical Average (Baseline)** | 99.84 | 0.122 | Strict chronological split (2025 unseen test year) |

>**Data Leakage Prevention:** Historical climatology (`Clim_Rain`) for the GRU model is computed strictly on `Year < 2024` training data, keeping 2024 for validation and 2025 as an unseen chronological test year.

---

## 📁 Project Structure

```text
Final_Gen_AI/
├── main.py                         # Main Streamlit application & AI pipeline
├── .env                            # API keys and model configuration (not committed)
├── cleaned_rainfall_dataset.csv    # Daily Indian rainfall dataset (2021–2025)
├── rainfall_rf_model.joblib        # Trained Random Forest Regressor
├── rf_encoders.joblib              # Categorical encoders (State, District, Station, Season)
├── rainfall_keras_gru.keras        # Trained PyTorch/Keras 3 GRU model
├── x_scaler.joblib                 # Feature scaler for GRU input sequences
├── y_scaler.joblib                 # Target scaler for GRU predictions
└── knowledge_base/                 # (Optional) Extra .txt or .md files for local RAG


🛠️ Tech Stack
Frontend: Streamlit

Machine Learning & Data: Scikit-learn, Pandas, NumPy, Joblib

Deep Learning: Keras 3 (PyTorch backend)

AI & Agent Frameworks: Google GenAI SDK (google-genai), Google ADK (google-adk)

Live Telemetry: Open-Meteo Forecast & Geocoding APIs (requests)


🚀 Setup & Installation

1. Create and Activate a Virtual Enviornment
    Open Terminal in VS Code make a folder in it using **mkdir 'your folder name'** after that use the below command to activate it
    python -m venv venv.\venv\Scripts\Activate.ps1

2. Install Dependencies

    Provided in requirements.txt file
    Use the below command to install the required library

    >pip install -r requirements.txt


3.  Create a .env file in the root directory:

    GEMINI_API_KEY='your_gemini_api_key_here'
    GEMINI_MODEL='Your Gemini Model'


4.  Run the Application

    streamlit run main.py

5. 💬 Example AI Assistant Queries
    Historical Trends: "What is the rainfall trend for Kerala?"

    ML & DL Forecasting: "Predict the rainfall for the next period for Ayilam."

    Model Comparison: "Which model gives better predictions?"

    Limitations & RAG: "Why might the prediction be inaccurate?" / "How was data leakage prevented?"

    Live Weather (Open-Meteo): "What is the current temperature and 7-day rainfall forecast in Trivandrum?"

    External IMD Search (Google ADK): "Are there any recent IMD rainfall alerts for Kerala?"


⚠️ Known Limitations
    No Live Atmospheric Inputs in ML/DL: Local models rely only on historical rainfall, coordinates, and cyclical month encodings—excluding real-time humidity, air pressure, wind speed, El Niño, and Indian Ocean Dipole (IOD) indices.

    5-Year Training Window: Trained on 2021–2025 data, which limits generalization to rare, multi-decade monsoon anomalies.

    Monthly Aggregation: Summing daily rainfall into monthly totals smooths out sudden single-day cloudbursts or cyclonic events.