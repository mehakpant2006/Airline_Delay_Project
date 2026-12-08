# ✈️ Airline Delay Prediction

Machine learning project that predicts whether an airline's flights at an airport in a month will have high delays, using a Streamlit web app.

**Target:** High Delay = 20% or more of arriving flights delayed by 15+ minutes.

## Files
| File | Work |
|---|---|
| `ni.ipynb` | Data analysis, model training, saving the model |
| `app.py` | Streamlit web app |
| `Airline_Delay_Cause_reduced_1MB.csv` | Dataset (6,464 airline-airport-month records, 2023) |
| `delay_model.pkl` | Trained model |
| `preprocessor.pkl` | Encoder and scaler |
| `requirements.txt` | Required libraries |

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
To train again, open `ni.ipynb` and click **Run All**.

## Note
Delay-cause columns (weather, carrier, late aircraft delay etc.) are not used as inputs because they directly contain the answer.
