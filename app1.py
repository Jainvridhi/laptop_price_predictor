import streamlit as st
import pickle
import numpy as np
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Model and Data Loading ---
# Use a caching decorator to load the model and data only once
@st.cache_resource
def load_model_and_data():
    """Loads the pickled model and data."""
    try:
        pipe = pickle.load(open('pipe.pkl', 'rb'))
       
        data = pickle.load(open('data.pkl', 'rb'))
        return pipe, data
    except FileNotFoundError:
        st.error("Error: 'pipe.pkl' or 'data.pkl' not found. Please ensure the model files are in the correct directory.")
        return None, None
    except Exception as e:
        st.error(f"An error occurred while loading the files: {e}")
        return None, None

pipe, data = load_model_and_data()

# --- App UI ---

if pipe is not None and data is not None:
    st.title("💻 Laptop Price Predictor")
    st.markdown("Fill in the details below, and our magic crystal ball (a.k.a Machine Learning Model) will predict the price for you!")
    st.divider()

    # --- Layout into Columns for a cleaner look ---

    # --- Row 1: Core Specifications ---
    st.subheader("Core Specifications")
    col1, col2, col3 = st.columns(3)
    with col1:
        
        company = st.selectbox('**Brand**', data['Company'].unique())
    with col2:
       
        type = st.selectbox('**Laptop Type**', data['TypeName'].unique())
    with col3:
        ram = st.selectbox('**RAM (in GB)**', sorted([2, 4, 6, 8, 12, 16, 24, 32, 64]))

    # --- Row 2: Display & Physical Attributes ---
    st.subheader("Display & Physical Attributes")
    col4, col5, col6 = st.columns(3)
    with col4:
        weight = st.number_input('**Weight (in kg)**', min_value=0.5, max_value=5.0, value=1.5, step=0.1)
    with col5:
        touchscreen = st.selectbox('**Touchscreen**', ['No', 'Yes'])
    with col6:
        ips = st.selectbox('**IPS Panel**', ['No', 'Yes'])
        
    # --- Row 3: Screen Details ---
    col7, col8 = st.columns([2,3]) # Give more space to resolution
    with col7:
        screen_size = st.slider('**Screen Size (inches)**', min_value=10.0, max_value=18.0, value=15.6, step=0.1)
    with col8:
        resolution = st.selectbox('**Screen Resolution**', ['1920x1080', '1366x768', '1600x900', '3840x2160', '3200x1800', '2880x1800', '2560x1600', '2560x1440', '2304x1440'])

    # --- Row 4: Internals ---
    st.subheader("Processor & Storage")
    col9, col10, col11 = st.columns(3)
    with col9:
       
        cpu = st.selectbox('**CPU Brand**', data['Cpu brand'].unique())
    with col10:
        hdd = st.selectbox('**HDD (in GB)**', [0, 128, 256, 512, 1024, 2048])
    with col11:
        ssd = st.selectbox('**SSD (in GB)**', [0, 8, 128, 256, 512, 1024])

    # --- Row 5: Graphics and OS ---
    col12, col13 = st.columns(2)
    with col12:
        
        gpu = st.selectbox('**GPU Brand**', data['Gpu brand'].unique())
    with col13:
       
        os = st.selectbox('**Operating System**', data['os'].unique())

    st.divider()

    # --- Prediction Button ---
    if st.button('✨ Predict Price', type="primary", use_container_width=True):
        # Add a little spinner for dramatic effect
        with st.spinner('🧙‍♂️ Consulting the tech spirits...'):
            time.sleep(1) # Simulate a thinking process

            # --- Data Preprocessing for Model ---
            touchscreen_val = 1 if touchscreen == 'Yes' else 0
            ips_val = 1 if ips == 'Yes' else 0

           
            x_res = int(resolution.split('x')[0])
            y_res = int(resolution.split('x')[1])
            
            # Defensive check for screen_size to avoid division by zero
            if screen_size > 0:
                ppi = ((x_res**2) + (y_res**2))**0.5 / screen_size
            else:
                ppi = 0 # Assign a default or handle as an error

            # Create the query array for the model
            query = np.array([company, type, ram, weight, touchscreen_val, ips_val, ppi, cpu, hdd, ssd, gpu, os], dtype=object)
            query = query.reshape(1, 12)

            # --- Prediction and Display ---
            try:
                prediction = int(np.exp(pipe.predict(query)[0]))
                
                # Display the result in a more attractive way
                st.success("Prediction Complete!")
                
                # Using columns to show the predicted price and a summary
                res_col1, res_col2 = st.columns([1,2])
                
                with res_col1:
                    st.metric(label="Predicted Price", value=f"₹ {prediction: ,}")
                    st.balloons()
                    
                with res_col2:
                    st.info("Based on your selection:")
                    st.markdown(f"""
                    - **Brand & Type:** {company} {type}
                    - **Processor:** {ram}GB RAM, {cpu} CPU, {gpu} GPU
                    - **Storage:** {ssd}GB SSD + {hdd}GB HDD
                    - **Display:** {screen_size}" {resolution} screen {'(with Touchscreen & IPS)' if touchscreen_val and ips_val else ('(with Touchscreen)' if touchscreen_val else ('(with IPS)' if ips_val else ''))}
                    - **OS:** {os}
                    """)
                    
            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")

# This else block runs if the model files failed to load
else:
    st.warning("Application could not start. Please check the logs for errors.")