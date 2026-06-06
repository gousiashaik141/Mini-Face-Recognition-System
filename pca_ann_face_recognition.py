import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import pickle

# Load LFW dataset
print("Downloading dataset...")
lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)
print("Dataset loaded successfully!")
X = lfw_people.data
y = lfw_people.target
target_names = lfw_people.target_names

# Encode target labels
le = LabelEncoder()
y = le.fit_transform(y)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply PCA
n_components = 150
pca = PCA(n_components=n_components, whiten=True).fit(X_train)
X_train_pca = pca.transform(X_train)
X_test_pca = pca.transform(X_test)

# Build ANN model
model = Sequential([
    Dense(256, activation='relu', input_shape=(n_components,)),
    Dense(128, activation='relu'),
    Dense(len(target_names), activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the ANN
model.fit(X_train_pca, y_train, epochs=20, batch_size=32, validation_split=0.1)

# Evaluate
loss, accuracy = model.evaluate(X_test_pca, y_test)
print(f"Test accuracy: {accuracy*100:.2f}%")

# Save model and PCA
model.save('model.h5')
with open('pca.pkl', 'wb') as f:
    pickle.dump(pca, f)

# Predict function
def predict_image(img_index):
    image = X_test[img_index].reshape(1, -1)
    image_pca = pca.transform(image)
    prediction = model.predict(image_pca)
    pred_label = np.argmax(prediction)
    print(f"Predicted: {target_names[pred_label]}, Actual: {target_names[y_test[img_index]]}")
    plt.imshow(X_test[img_index].reshape(50, 37), cmap='gray')
    plt.title(f"Prediction: {target_names[pred_label]}")
    plt.axis('off')
    plt.show()

# Example usage
predict_image(0)
