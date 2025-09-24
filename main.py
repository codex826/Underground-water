import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

st.title("Groundwater Level Analysis & Prediction")

# Upload dataset
st.header("Upload DWLR Station Data")
uploaded_file = st.file_uploader("District_Statewise_Well", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("Sample Data", data.head())

    # Select features and target
    st.header("Select Features and Target")
    all_columns = data.columns.tolist()
    features = st.multiselect("Select feature columns", all_columns)
    target = st.selectbox("Select target column (e.g., Water Level)", all_columns)

    if features and target:
        X = data[features]
        y = data[target]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        st.write(f"Model Mean Squared Error: {mse:.2f}")

        # Predict on new data
        st.header("Predict Groundwater Level")
        input_data = {}
        for feature in features:
            value = st.number_input(f"Input value for {feature}", float(data[feature].min()), float(data[feature].max()))
            input_data[feature] = value

        if st.button("Predict"):
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]
            st.success(f"Predicted Groundwater Level: {prediction:.2f}")

st.info("This app helps analyze and predict groundwater levels using machine learning. Upload your DWLR station data to get started.")