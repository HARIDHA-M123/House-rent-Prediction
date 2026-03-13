import pickle

# Load label encoders from trained model or create mappings
LOCATION_MAPPING = {
    'mumbai': 0,
    'delhi': 1,
    'bangalore': 2,
    'hyderabad': 3,
    'chennai': 4,
    'kolkata': 5,
    'pune': 6,
    'ahmedabad': 7
}

PROPERTY_TYPE_MAPPING = {
    'apartment': 0,
    'house': 1,
    'villa': 2,
    'studio': 3
}

FURNISHING_STATUS_MAPPING = {
    'unfurnished': 0,
    'semi-furnished': 1,
    'furnished': 2
}

def preprocess_input(location, property_type, bedroom, bathroom, area, floor, furnishing_status):
    """
    Preprocess user input for model prediction
    
    Parameters:
    - location: string (e.g., 'mumbai')
    - property_type: string (e.g., 'apartment')
    - bedroom: int
    - bathroom: int
    - area: float
    - floor: int
    - furnishing_status: string (e.g., 'unfurnished')
    
    Returns:
    - features: list of encoded values
    """
    
    # Encode categorical variables
    location_encoded = LOCATION_MAPPING.get(location.lower(), 0)
    property_type_encoded = PROPERTY_TYPE_MAPPING.get(property_type.lower(), 0)
    furnishing_status_encoded = FURNISHING_STATUS_MAPPING.get(furnishing_status.lower(), 0)
    
    # Create feature array
    features = [
        location_encoded,
        property_type_encoded,
        bedroom,
        bathroom,
        area,
        floor,
        furnishing_status_encoded
    ]
    
    return features
