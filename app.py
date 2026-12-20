
import streamlit as st
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# --- 1. Load Model and Preprocessing Components ---
# Load the trained KNN model
with open('knn_model.pkl', 'rb') as file:
    knn_model = pickle.load(file)

# Recreate LabelEncoder for 'delayed' target
# We need the original 'df' to fit the LabelEncoder correctly
# This assumes 'df' is available from previous cells or recreated appropriately
# For deployment, ensure 'df' or the label encoder mapping is accessible.
# For this app, we will use a dummy fit to get the classes 'no' and 'yes' in the correct order.
le = LabelEncoder()
le.fit(['no', 'yes']) # Fit with all possible classes

# The X_train_columns were determined during model training.
# For deployment, these columns are essential to ensure the input data has the same structure.
# We will use the X_train_columns from the kernel state.
# Note: In a real deployment, you would typically save X_train.columns alongside your model.
# For this example, we assume X_train_columns is still in memory from previous execution.

# --- 2. Define Prediction Function ---
def predict_delayed(input_data, X_train_columns, le, model):
    # Create a DataFrame from input data
    input_df = pd.DataFrame([input_data])

    # One-hot encode categorical features (consistent with training)
    input_df_encoded = pd.get_dummies(input_df, drop_first=True)

    # Align columns with X_train_columns. Reindex and fill missing columns with 0
    # This ensures that the input_df has the same columns and order as X_train
    input_df_final = input_df_encoded.reindex(columns=X_train_columns, fill_value=0)

    # Make prediction
    prediction_numeric = model.predict(input_df_final)

    # Decode the prediction
    prediction_label = le.inverse_transform(prediction_numeric)
    return prediction_label[0]

# --- 3. Streamlit UI ---
st.title('KNN Delivery Delay Prediction App')

st.write('Enter the details of the delivery to predict if it will be delayed.')

# Input widgets for features
# Numerical inputs
distance_km = st.number_input('Distance (km)', min_value=0.1, max_value=300.0, value=150.0)
package_weight_kg = st.number_input('Package Weight (kg)', min_value=0.1, max_value=50.0, value=25.0)
delivery_rating = st.slider('Delivery Rating', min_value=1, max_value=5, value=4)
delivery_cost = st.number_input('Delivery Cost', min_value=0.0, max_value=2000.0, value=800.0)

# Categorical inputs - using unique values from the original df for options
# For simplicity, getting unique values directly from df for selectbox options
# In a real app, these would ideally be loaded from a config or precomputed list
# We'll hardcode some unique values based on observation from the original df head for this example.
# For a robust app, ensure these are loaded dynamically or provided accurately.
delivery_partner_options = ['delhivery', 'xpressbees', 'shadowfax', 'dhl', 'ecom express', 'blue dart', 'fedex', 'ekart']
package_type_options = ['automobile parts', 'cosmetics', 'groceries', 'electronics', 'clothing', 'medicines', 'documents', 'fragile items', 'furniture']
vehicle_type_options = ['bike', 'ev van', 'truck', 'van', 'electric scooter', 'auto']
delivery_mode_options = ['same day', 'express', 'two day', 'next day']
region_options = ['west', 'central', 'east', 'north', 'south']
weather_condition_options = ['clear', 'cold', 'rainy', 'foggy', 'windy', 'stormy']

delivery_partner = st.selectbox('Delivery Partner', options=delivery_partner_options)
package_type = st.selectbox('Package Type', options=package_type_options)
vehicle_type = st.selectbox('Vehicle Type', options=vehicle_type_options)
delivery_mode = st.selectbox('Delivery Mode', options=delivery_mode_options)
region = st.selectbox('Region', options=region_options)
weather_condition = st.selectbox('Weather Condition', options=weather_condition_options)

# Create a dictionary of input features
input_features = {
    'distance_km': distance_km,
    'package_weight_kg': package_weight_kg,
    'delivery_rating': delivery_rating,
    'delivery_cost': delivery_cost,
    'delivery_partner': delivery_partner,
    'package_type': package_type,
    'vehicle_type': vehicle_type,
    'delivery_mode': delivery_mode,
    'region': region,
    'weather_condition': weather_condition
}

if st.button('Predict Delay'):
    # Pass X_train_columns (from global scope) to the prediction function
    prediction = predict_delayed(input_features, X_train_columns, le, knn_model)
    if prediction == 'yes':
        st.error('Prediction: The delivery is likely to be **Delayed**')
    else:
        st.success('Prediction: The delivery is likely to be **On Time**')

# To run this Streamlit app, save the code to a .py file (e.g., app.py)
# and run `streamlit run app.py` from your terminal.
