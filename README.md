# Face Recognition using PCA + ANN

This project uses PCA (Principal Component Analysis) for feature extraction and ANN (Artificial Neural Network) for face classification.

## Dataset
- LFW (Labeled Faces in the Wild) dataset from scikit-learn.

## How It Works
1. Face images are loaded from LFW dataset.
2. PCA reduces dimensionality.
3. ANN classifies reduced features.

## Run the Code
```bash
pip install -r requirements.txt
python pca_ann_face_recognition.py
```

## Output
- Model Accuracy
- Face image with predicted name.
