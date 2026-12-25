# Car Price Predictor

A machine learning web application that estimates the resale price of a used car from its model, company, year, fuel type, and kilometres driven.

## Features

- Cleans the Quikr used-car dataset
- Removes invalid prices, missing values, and `Ask For Price` rows
- Uses a Random Forest regression model
- Encodes car model, company, and fuel type with one-hot encoding
- Provides a professional Streamlit web interface
- Filters available car models when a company is selected
- Displays the estimated price in Indian rupees
- Includes a Jupyter Notebook for analysis and experimentation

## Project Files

- `app.py` - Streamlit web application
- `quikr_car.csv` - Original dataset
- `quikr_car_cleaned.csv` - Cleaned dataset
- `car_price_predictor.ipynb` - Jupyter/Colab analysis notebook
- `requirements.txt` - Python dependencies

## Model Inputs

The model uses these inputs:

- Car model/name
- Company
- Purchase year
- Fuel type
- Kilometres driven

The output is an estimated resale price. It is an approximate prediction and can differ from the actual market price based on car condition, location, insurance, and demand.

## Run Locally

Open PowerShell in the project folder and run:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with GitHub.
3. Select **New app**.
4. Choose repository: `arvindk91068/Car-Price-Predictor-`.
5. Select branch: `main`.
6. Set the main file path to: `app.py`.
7. Choose any available unique app subdomain, such as `car-price-predictor-arvindk91068`.
8. Click **Deploy**.

Live app: [https://car-price-predictor-smart.streamlit.app/](https://car-price-predictor-smart.streamlit.app/).
Use this public `.streamlit.app` URL when sharing the app; the `share.streamlit.io/app/...`
URL is for managing the app and may show an access error to visitors.

## Privacy

The GitHub repository can be kept private. A public Streamlit URL allows people to use the prediction app, but it does not give them permission to edit the GitHub repository. Do not store passwords, API keys, or other sensitive information in the repository.

## License

This project is for educational and demonstration purposes.
