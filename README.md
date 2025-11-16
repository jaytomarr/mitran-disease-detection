# Dog Skin Disease Detection

This project is a skin disease classifier for dogs and cats, built using a machine learning model. The application allows users to upload an image of their pet's skin and receive a diagnosis.

## Features

- **Image Upload**: Users can upload images in JPG, JPEG, or PNG formats.
- **Model Prediction**: The application processes the uploaded image and predicts the type of skin disease.
- **Confidence Score**: Displays the confidence level of the prediction.

## How to Use

1. **Upload an Image**: Click on the "Choose an image..." button to upload an image of the pet's skin.
2. **View Prediction**: Once the image is uploaded, the application will display the predicted skin disease and the confidence score.

## Technical Details

- **Model**: The application uses a ResNet18 model, which is loaded from `resnet18_skin_disease.pth`.
- **Classes**: The model predicts among four classes: flea allergy, hotspot, mange, and ringworm.
- **Image Processing**: The uploaded image is resized to 224x224 pixels, normalized, and converted to a tensor for model input.
- **Prediction**: The model uses PyTorch to infer the type of skin disease and calculates the confidence using softmax probabilities.

## Requirements

- Python 3.x
- Streamlit
- PyTorch
- torchvision
- PIL (Python Imaging Library)

## Setup

1. Clone the repository.
2. Install the required packages using `pip install -r requirements.txt`.
3. Run the application using `streamlit run app.py`.

## Acknowledgments

This project uses a pre-trained ResNet18 model for skin disease classification. 