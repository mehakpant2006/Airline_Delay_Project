import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Airline Delay Prediction", page_icon="✈️")

st.title("✈️ Airline Delay Prediction")
st.write("Enter flight details below to check whether delays are likely to be High or Normal.")

# Load model and preprocessor
try:
    model = joblib.load("delay_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    data = pd.read_csv("Airline_Delay_Cause_reduced_1MB.csv")
except Exception as e:
    st.error("Could not load the model or data files. Run ni.ipynb first.")
    st.code(str(e))
    st.stop()

carriers = data[["carrier", "carrier_name"]].drop_duplicates().sort_values("carrier_name")
carrier_names = dict(zip(carriers["carrier"], carriers["carrier_name"]))
airports = data[["airport", "airport_name"]].drop_duplicates().sort_values("airport")
airport_names = dict(zip(airports["airport"], airports["airport_name"]))

col1, col2 = st.columns(2)

with col1:
    carrier = st.selectbox("Airline", list(carrier_names), format_func=lambda c: f"{carrier_names[c]} ({c})")
    airport = st.selectbox("Airport", list(airport_names), format_func=lambda a: f"{a} - {airport_names[a]}")
    month = st.selectbox("Month", list(range(1, 13)), index=7)

with col2:
    flights = st.number_input("Arriving flights in the month", min_value=1, value=300)
    cancelled = st.number_input("Cancelled flights", min_value=0, value=5)
    diverted = st.number_input("Diverted flights", min_value=0, value=1)

if st.button("🔍 Check Delay", use_container_width=True):
    row = pd.DataFrame([{
        "carrier": carrier,
        "airport": airport,
        "month": month,
        "arr_flights": flights,
        "arr_cancelled": cancelled,
        "arr_diverted": diverted,
    }])

    try:
        features = preprocessor.transform(row)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]

        if prediction == 1:
            st.error("⚠️ High delays are likely")
        else:
            st.success("✅ Delays are likely Normal")

        st.write(f"High delay probability: {probability:.1%}")

    except Exception as e:
        st.error("Prediction error:")
        st.code(str(e))
