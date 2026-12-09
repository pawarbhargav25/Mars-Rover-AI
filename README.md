
# 🚀 Mars Rover AI – Terrain Segmentation

An AI-powered Mars terrain segmentation application using a
U-Net deep learning architecture and Streamlit.

## Features

- Mars surface image upload
- Soil, Bedrock, Sand and Big Rock classification
- Pixel-wise terrain segmentation
- Original and predicted image comparison
- Terrain overlay visualization
- Terrain percentage distribution
- Model confidence display
- Downloadable segmentation output

## Tech Stack

- Python
- PyTorch
- U-Net
- NumPy
- Streamlit
- Pillow

## Terrain Classes

| ID | Terrain |
|---|---|
| 0 | Soil |
| 1 | Bedrock |
| 2 | Sand |
| 3 | Big Rock |

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

## Model

The trained U-Net model is stored in `models/`.

## Author

Bhargav Pawar
