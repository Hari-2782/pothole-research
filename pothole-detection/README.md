# Pothole Detection Project

## Overview
This project implements a pothole detection system using the YOLO (You Only Look Once) model. The goal is to accurately identify and locate potholes in images and videos, which can be crucial for road safety and maintenance.

## Project Structure
The project is organized into the following directories and files:

- **src/**: Contains the source code for the project.
  - **__init__.py**: Marks the directory as a Python package.
  - **config.py**: Configuration settings for file paths, model parameters, and training settings.
  - **dataset.py**: Functions for loading and preprocessing the dataset, including data augmentation and splitting.
  - **model.py**: Definition of the YOLO model architecture and methods for training and saving the model.
  - **validator.py**: Functions for validating the model's performance, calculating metrics like precision, recall, and mAP.
  - **inference.py**: Functions for running inference on new data, including loading the trained model and processing input images or videos.

- **notebooks/**: Contains Jupyter Notebooks for interactive development and experimentation.
  - **main_pipeline.ipynb**: The main pipeline for orchestrating the workflow of dataset preparation, model training, validation, and inference.

- **data/**: Directory for storing datasets. (Contains a .gitkeep file to ensure the directory is tracked in version control.)

- **models/**: Directory for storing trained model weights. (Contains a .gitkeep file to ensure the directory is tracked in version control.)

- **outputs/**: Directory for storing output results, such as processed images or videos. (Contains a .gitkeep file to ensure the directory is tracked in version control.)

- **requirements.txt**: Lists the dependencies required for the project, including libraries like TensorFlow, PyTorch, OpenCV, and any other necessary packages.

## Installation
To set up the project, follow these steps:

1. Clone the repository:
   ```
   git clone <repository-url>
   cd pothole-detection
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage
To run the main pipeline, open the Jupyter Notebook located in the `notebooks/` directory:

1. Launch Jupyter Notebook:
   ```
   jupyter notebook
   ```

2. Open `main_pipeline.ipynb` and follow the instructions within the notebook to prepare the dataset, train the model, validate it, and run inference on new data.

## Contributing
Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License
This project is licensed under the MIT License. See the LICENSE file for more details.