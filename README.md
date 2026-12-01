Industrial Surface Defect Classification


A machine learning project for classifying industrial steel surface defects using image processing, handcrafted feature extraction, and traditional ML algorithms.


Dataset


- Dataset: NEU Surface Defect Database (NEU-DET)
- Classes: Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, Scratches


Methodology


- Image preprocessing and resizing
- Feature extraction using LBP, HOG, FFT, Gabor filters, and Blob features
- Classification using:
  - Support Vector Machine (SVM)
  - Logistic Regression
  - Random Forest
- Model evaluation using 5-fold cross-validation, accuracy, macro-F1, and confusion matrix.


Tech Stack


Python, OpenCV, Scikit-learn, NumPy, Matplotlib, Joblib


Project Structure


├── src/

├── results/

├── run.py

├── predict.py

├── requirements.txt

└── README.md


Setup


git clone <repository-url>
cd industrial-surface-defect-classification


python -m venv .venv
source .venv/bin/activate


pip install -r requirements.txt


Place the NEU-DET dataset in the expected "data/" directory structure, then run:


python run.py


To classify an individual image:


python predict.py path/to/image.jpg


Objective


To explore how image processing and machine learning techniques can be applied to automated industrial surface defect classification.


Future Improvements


- Experiment with deep learning approaches.
- Improve classification performance.
- Explore real-time defect detection.
