Laptop Price Prediction Project
This project predicts the price of laptops based on their technical specifications. The entire workflow, from data cleaning and feature engineering to model training and deployment as a web application, is included.

laptop_price_predictor.ipynb: A Jupyter Notebook containing the complete data analysis, preprocessing, feature engineering, and model training process.

app.py: A Streamlit script that loads the pre-trained model and provides a user-friendly web interface to get price predictions for custom laptop configurations.

 Features
Data Cleaning: Handles messy columns like 'Ram', 'Weight', and 'Memory'.

Feature Engineering: Creates valuable new features like 'PPI' (Pixels Per Inch), simplifies 'CPU' and 'GPU' names, and categorizes the 'OS'.

Model Evaluation: Compares multiple regression models (Linear Regression, Ridge, Lasso, KNN, Random Forest, XGBoost, etc.) to find the best performer.

Interactive Web App: A simple UI built with Streamlit allows users to select laptop features and get a real-time price prediction.

🛠️ Tech Stack & Libraries
Language: Python

Data Analysis & Manipulation: Pandas, NumPy

Data Visualization: Matplotlib, Seaborn

Machine Learning: Scikit-learn, XGBoost

Web Framework: Streamlit

⚙️ Local Setup and Installation
To run this project on your local machine, follow these steps:

1. Prerequisites:

Python 3.8 or higher installed.

pip (Python package installer).

2. Clone the Repository:

Bash

git clone https://github.com/your-username/laptop-price-predictor.git
cd laptop-price-predictor
3. Create a Virtual Environment (Recommended):

Bash

# For Windows
python -m venv venv
.\venv\Scripts\activate

# For macOS / Linux
python3 -m venv venv
source venv/bin/activate
4. Install Dependencies:
Create a file named requirements.txt in the project root with the following content:

streamlit
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
Then, install all the required libraries:

Bash

pip install -r requirements.txt
5. Ensure Model Files are Present:
Make sure the pipe.pkl and data.pkl files (generated from your Jupyter Notebook) are in the root directory of the project.

🚀 Usage
There are two main components to this project: the analysis notebook and the web app.

1. To Explore the Data Analysis and Model Training:
Run Jupyter Notebook and open the laptop_price_predictor.ipynb file:

Bash

jupyter notebook laptop_price_predictor.ipynb
2. To Run the Web Application:
Execute the following command in your terminal from the project's root directory:

Bash

streamlit run app.py
This will start the application and provide a local URL (usually http://localhost:8501) to view it in your web browser.

🧠 Model & Feature Details
Target Variable: The Price column was highly skewed, so it was log-transformed (np.log(Price)) before training to create a more normal distribution, which improves model performance. The final prediction in the app is converted back using np.exp().

Model: The final model is a Pipeline that combines a ColumnTransformer (for one-hot encoding categorical features) with an XGBoost Regressor. This model was selected as it provided the highest R² score and lowest Mean Absolute Error during evaluation.

Feature Engineering Highlights:

PPI: The screen size, resolution, and IPS status were combined to create a single 'Pixels Per Inch' feature.

CPU/GPU: Processor and graphics card names were simplified to their core brand and series.

Storage: The 'Memory' column was parsed to create separate numerical columns for HDD and SSD capacity.