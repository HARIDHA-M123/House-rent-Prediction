# House Rent Prediction System

A machine learning-powered web application that predicts house rent based on various property features.

## Features

- 🚀 Fast and accurate rent predictions
- 📊 Random Forest Regression model
- 🎯 User-friendly web interface
- 🏠 Supports multiple cities across India
- 📱 Responsive design

## Project Structure

```
house-rent-prediction/
├── app.py                      # Main Flask application
├── train_model.py              # Model training script
├── model.pkl                   # Trained ML model
├── House_Rent_Dataset.csv      # Training dataset
├── static/
│   ├── css/
│   │   └── style.css           # Styling
│   └── images/
│       └── house.jpg           # Background image
├── templates/
│   ├── index.html              # Home page
│   ├── predict.html            # Prediction form
│   └── result.html             # Results display
├── utils/
│   └── preprocess.py           # Preprocessing functions
└── README.md                   # This file
```

## Installation

1. **Install dependencies:**
```bash
pip install flask pandas numpy scikit-learn
```

2. **Train the model (first time only):**
```bash
python train_model.py
```

3. **Run the application:**
```bash
python app.py
```

4. **Access the app:**
Open your browser and go to `http://127.0.0.1:5000/`

## Usage

1. Navigate to the prediction page
2. Enter property details:
   - Location (city)
   - Property type (apartment, house, villa, studio)
   - Number of bedrooms and bathrooms
   - Area in square feet
   - Floor number
   - Furnishing status
3. Click "Predict Rent" to get the estimated monthly rent

## Features Included

- **Location**: Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Kolkata, Pune, Ahmedabad
- **Property Types**: Apartment, House, Villa, Studio
- **Furnishing Status**: Unfurnished, Semi-Furnished, Furnished

## Technology Stack

- **Backend**: Flask (Python)
- **Machine Learning**: Scikit-learn (Random Forest Regressor)
- **Frontend**: HTML, CSS, JavaScript
- **Data Processing**: Pandas, NumPy

## Dataset

The dataset includes real estate properties from major Indian cities with features like:
- Location
- Property Type
- Bedroom/Bathroom count
- Area (sq ft)
- Floor number
- Furnishing status
- Monthly Rent (target variable)

## Model Accuracy

The Random Forest model achieves high accuracy with R² scores typically above 0.85 on test data.

## License

This project is for educational purposes.
