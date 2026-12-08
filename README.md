# Land Use Classification from Satellite Images

This project compares convolutional neural networks with models trained on flattened satellite images. It uses the EuroSAT RGB dataset to classify land use into 10 classes.

The main result is 86.5% test accuracy with a regularized CNN trained with Adam.


## Dataset

EuroSAT RGB contains 27,000 Sentinel-2 satellite images. Each image is 64 × 64 pixels and has three color channels. The images cover 10 land use classes:

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

Dataset source: [EuroSAT RGB on Kaggle](https://www.kaggle.com/datasets/waseemalastal/eurosat-rgb-dataset)

The dataset was introduced by Helber et al. in the 2019 paper, *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*.

## Requirements

The notebook uses PyTorch, scikit-learn, pandas, matplotlib, Pillow, and Gradio.

```bash
pip install torch scikit-learn pandas matplotlib pillow "gradio>=6.0"
```

The notebook also installs or upgrades Gradio automatically before building the dashboard. An internet connection is required to download the dataset.

## How to run

1. Open `notebooks/EuroSAT_Land_Use_CNN_Optimized.ipynb` in Google Colab or Jupyter.
2. Run the cells from top to bottom.
3. The first data cell downloads EuroSAT if `EuroSAT_data/` is not already present.
4. The final cell builds and launches the Gradio dashboard.

Training time depends on the available CPU or GPU. The notebook reads images from disk in batches instead of storing all 27,000 images in RAM. Temporary models and optimizer states are also released between experiments.

## Methods

The dataset is split into:

- 70% training: 18,900 images
- 15% validation: 4,050 images
- 15% test: 4,050 images

The split is stratified, so the class proportions remain similar in each part.

The main CNN has three convolutional blocks with 16, 32, and 64 feature maps. Each block contains convolution, batch normalization, ReLU, and max pooling. A fully connected layer with 128 units feeds the 10-class output.

The project also trains two flattened-image baselines:

- A linear softmax model using 32 × 32 RGB images
- An ANN using flattened 64 × 64 RGB images

The final CNN uses Adam, dropout with probability 0.5, and random horizontal flips and 90 degree rotations.

## Main results

| Model | Test accuracy |
|---|---:|
| Linear softmax baseline | 42.5% |
| ANN baseline | 44.1% |
| CNN with SGD | 66.4% |
| CNN with SGD and momentum | 86.8% |
| CNN with Adam | 86.9% |
| CNN with Adam, dropout, and augmentation, 10 epochs | 81.8% |
| Final CNN, 25 epochs | 86.5% |

The unregularized Adam model reached 92.4% training accuracy and 86.9% test accuracy. The final regularized model reached 87.1% training accuracy and 86.5% test accuracy, so regularization reduced the train-test gap.

Five-fold cross-validation gave accuracies from 80.3% to 83.2%, with a mean of 81.6% and a standard deviation of 1.1%. Those runs used different splits and 10 training epochs, so their mean is not directly comparable with the final 25-epoch test score.

## Dashboard

The final notebook cell launches a Gradio dashboard with five sections:

1. **Classify + explain:** upload an image, view the prediction and five class probabilities, and inspect a Grad-CAM overlay.
2. **Test errors:** browse and filter incorrect test predictions.
3. **Evaluation:** view the confusion matrix, overall metrics, and class-level metrics.
4. **Training:** view training curves, optimizer results, and cross-validation results.
5. **Dataset + model:** review the split, class balance, architecture, and saved files.

All dashboard results come from the current notebook run.

## Possible next steps

- Train the final CNN for more epochs.
- Test a pretrained network.
- Try the full 13-band EuroSAT dataset instead of RGB only.
