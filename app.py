from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
from utils.preprocess import preprocess_input

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET'])
def predict_page():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        location = request.form.get('location')
        property_type = request.form.get('property_type')
        bedroom = int(request.form.get('bedroom'))
        bathroom = int(request.form.get('bathroom'))
        area = float(request.form.get('area'))
        floor = int(request.form.get('floor'))
        furnishing_status = request.form.get('furnishing_status')
        
        # Preprocess input
        features = preprocess_input(
            location=location,
            property_type=property_type,
            bedroom=bedroom,
            bathroom=bathroom,
            area=area,
            floor=floor,
            furnishing_status=furnishing_status
        )
        
        # Make prediction
        prediction = model.predict([features])[0]
        predicted_rent = round(prediction, 2)
        
        return render_template('result.html', 
                             predicted_rent=predicted_rent,
                             location=location,
                             property_type=property_type,
                             bedroom=bedroom,
                             bathroom=bathroom,
                             area=area,
                             floor=floor,
                             furnishing_status=furnishing_status)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
