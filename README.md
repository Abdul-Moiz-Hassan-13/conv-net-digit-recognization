# Sign Language Digits Dataset Project

## Overview
This project involves the use of a dataset for recognizing sign language digits. The dataset is used to train a convolutional neural network (CNN) to classify images of hand signs representing digits from 0 to 9.

## Dataset
The original dataset can be found at the following link:
- [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset/tree/master/Dataset)

## Project Structure
- `buildDataset.py`: Script to build the dataset.
- `convNet.py`: Script to train and evaluate the convolutional neural network.
- `Results.csv`: CSV file containing results of the model evaluation.
- `Results.txt`: Text file with additional results and notes.
- `Examples/`: Folder containing example images.
- `Raw Dataset/`: Folder containing the raw dataset images organized by digit.
- `Refined Dataset/`: Folder containing the processed dataset in `.npy` format.
  - `X.npy`: Features for the model.
  - `Y.npy`: Labels for the model.

## Usage
1. Clone the repository.
2. Run `buildDataset.py` to prepare the dataset.
3. Execute `convNet.py` to train the model.

## Requirements
- Python 3.x
- Required libraries: TensorFlow, NumPy, etc.

## License
This project is licensed under the MIT License.
