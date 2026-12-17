# Car Price Prediction

A Flask web app that estimates the selling price of a used car from its age, current showroom price, mileage, fuel type, seller type, transmission and number of previous owners.

![The app's form and a predicted price](docs/screenshot.png)

## Results

A random forest regressor, trained on 210 cars and tested on 91 it had not seen:

| Metric | Test score |
|---|---|
| R² | 0.913 |
| Mean absolute error | 0.77 |
| Root mean squared error | 1.61 |

Prices are in the dataset's own unit, lakhs of rupees (1 lakh = ₹100,000), so the typical error is about ₹77,000. With only 301 cars in the dataset, treat the predictions as a demonstration rather than a valuation.

## Run it locally

Tested with Python 3.12.

```bash
git clone https://github.com/utsav-805/Car-Price-Prediction.git
cd Car-Price-Prediction
python -m venv myenv
myenv\Scripts\activate        # macOS/Linux: source myenv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and fill in the form. Enter the showroom price in lakhs: for ₹9,54,000, type `9.54`.

## API

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 5, "Present_Price": 9.54, "Kms_Driven": 43000, "Fuel_Type": "Diesel", "Seller_Type": "Dealer", "Transmission": "Manual", "Owner": 0}'
```

```json
{"predicted_price": 5.9}
```

## How it works

[`Car price prediction.ipynb`](Car%20price%20prediction.ipynb) covers the data exploration, feature encoding, training and evaluation. [`app.py`](app.py) loads the saved model, `car_price_1.pkl`, and serves the form and the `/predict` endpoint.
