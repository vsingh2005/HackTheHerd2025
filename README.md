# HackTheHerd2025 - Food Waste Classifier

Computer vision produce classification pipeline and waste tracking dashboard built for HackTheHerd 2025.

## Overview

Trained a convolutional neural network on produce image datasets to detect fruit freshness and built a live inference dashboard to log organic waste metrics in real time.

## Key Components

- **CNN Freshness Classifier**: Keras model trained on multi-class produce freshness datasets.
- **Live Video Inference**: OpenCV stream capturing frames, running inference, and generating bounding boxes with confidence scores.
- **Event Logging & Dashboard**: Streamlit dashboard connected to a local event log tracking waste trends over time.

## Tech Stack

Python, TensorFlow/Keras, OpenCV, Streamlit, Pandas, NumPy