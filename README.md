# Produce Freshness & Food Waste Classifier

A computer vision application developed for HackTheHerd 2025 that identifies produce categories and classifies freshness states from camera feeds to monitor and log food waste.

## Overview

Commercial food waste in cafeterias and grocery distribution can be significantly mitigated through automated optical inspection. This project combines convolutional neural networks for image classification with real-time video stream processing and an analytics logging dashboard.

## Core Features

- **Deep Learning Classifier**: Utilizes a convolutional neural network built with TensorFlow and Keras, trained to classify fruit and vegetable items and distinguish fresh produce from spoiled items.
- **Live Video Inference**: Captures live camera frames using OpenCV, performs bounding-box localization, and displays class prediction confidence scores in real time.
- **Waste Analytics Dashboard**: Logs classification events with timestamps and estimated waste volumes into a local SQLite/Pandas datastore, visualizable through an interactive Streamlit dashboard.

## Technology Stack

- **Computer Vision & ML**: TensorFlow, Keras, OpenCV
- **Dashboard & Interface**: Streamlit
- **Data Manipulation**: Pandas, NumPy

## Getting Started

```bash
git clone https://github.com/vsingh2005/HackTheHerd2025.git
cd HackTheHerd2025
pip install tensorflow opencv-python streamlit pandas
streamlit run app.py
```