# HackTheHerd2025 - Computer Vision Food Waste Classifier

A computer vision pipeline and real-time inference dashboard developed for the HackTheHerd 2025 hackathon to classify fruit freshness and log organic food waste metrics.

## Overview

Food waste in dining and commercial kitchens often goes unmeasured due to manual tracking friction. This project integrates a convolutional neural network (CNN) trained on produce freshness datasets with a real-time tracking dashboard to automate waste logging.

## Features

- **Produce Quality Classification**: Convolutional neural network model trained to classify fruit state and freshness levels.
- **Live Camera Inference**: Real-time video stream classification with bounding boxes and freshness confidence scores.
- **Automated Waste Logging**: Automatically timestamps and logs waste categorization events to CSV for operational analytics.
- **Analytics Dashboard**: Interactive Streamlit interface visualizing waste trends, item volume, and reduction metrics.

## Tech Stack

- **Language**: Python 3.10+
- **Deep Learning**: TensorFlow / Keras, OpenCV
- **Data & Dashboard**: Streamlit, Pandas, NumPy

## Project Structure

```
HackTheHerd2025/
├── live_fruit_train.py   # Model training and dataset preprocessing pipeline
├── fruit_model.h5        # Trained Keras CNN model weights
├── inference.py          # Live video stream inference & classification
├── dashboard.py          # Real-time analytics dashboard
├── waste_log.csv         # Event logging store
└── labels.txt            # Classification class labels
```

## Getting Started

```bash
# Clone repository
git clone https://github.com/vsingh2005/HackTheHerd2025.git
cd HackTheHerd2025

# Install dependencies
pip install tensorflow opencv-python streamlit pandas

# Run inference dashboard
streamlit run dashboard.py
```