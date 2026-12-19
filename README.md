# NYC Taxi Fare Prediction
Data Bootcamp Final Project: Evelyn Zhang, Helen Deng, Grace Liu

## Project Overview

This project uses machine learning to predict New York City taxi fares based on pickup and dropoff locations, trip distance, passenger count, and time of travel. We compare traditional linear regression models with a pretrained artificial neural network from Hugging Face to determine whether fine-tuning improves prediction accuracy.

**Research question:** How accurately can we predict the fare of a New York City taxi ride using information about where and when the trip takes place?

We initially intended to predict Uber fares because of their variability. However, after exploring the dataset, we found that the pricing patterns resembled traditional taxi fares and shifted our focus to taxi fare prediction. Taxi fares in NYC are based on  a minimum fee, meter-based fee, slow-traffic charge, and mandatory tolls and fares.

**Best result:** Our fine-tuned neural network achieved a test RMSE of **$3.54**, approximately 62% lower than the baseline.

## Dataset

We used the [Uber Fares Dataset](https://www.kaggle.com/datasets/yasserh/uber-fares-dataset) from Kaggle, downloaded using `kagglehub`.

- Original dataset: 200,000 observations and 9 columns
- Cleaned dataset: 191,800 observations (95.9% retained)
- Time period: 2009–2015
- Target variable: `fare_amount` (USD)
- Training set: 153,440 trips (80%)
- Test set: 38,360 trips (20%)

### Data Cleaning and Feature Engineering

We removed unnecessary identifier columns, missing values, unrealistic fares and passenger counts, and trips outside the NYC area. We retained fares between $2.50 and $200, passenger counts between 1 and 6, and trips with straight-line distances greater than 0.1 km.

We calculated distance using the Haversine formula and extracted time-related features from pickup timestamps.

| Feature | Description |
| --- | --- |
| `pickup_latitude`, `pickup_longitude` | Starting coordinates |
| `dropoff_latitude`, `dropoff_longitude` | Destination coordinates |
| `passenger_count` | Number of passengers |
| `dist_km` | Straight-line distance in kilometers |
| `Hour` | Hour of pickup |
| `AMorPM` | Morning or afternoon/evening indicator |
| `Weekday` | Day of the week |
| `Year` | Year of the trip (used in full linear regression, not the neural network) |

## Exploratory Data Analysis

### Fare Distribution

The distribution is right-skewed, with most fares concentrated at lower prices. The average fare is $11.30, and the median is $8.50. A smaller number of expensive trips creates a long right tail.

### Fare vs. Distance

Distance has a strong positive correlation with fare (0.899), making it a particularly useful predictor. Horizontal clusters around $50 may reflect flat-rate airport trips, although the dataset does not explicitly identify them.

### Fare by Year

Average fares increased from $9.94 in 2009 to $12.92 in 2015, an increase of approximately 30%.

### Fare by Hour and Day of Week

Average fares show variation in average fares, including a pronounced peak around hour 5 of the original timestamp. 

Average fares are relatively consistent across weekdays, with Sunday having the highest average and Saturday the lowest. Passenger count also shows relatively small differences in average fares.

## Modeling Methodology

All models were evaluated on the same randomly selected 20% test set using a random seed of 42. We used root mean squared error (RMSE), measured in dollars, as the evaluation metric. Lower RMSE indicates better predictive performance and penalizes larger errors more heavily.

### 1. Baseline Model

Predicts the mean training-set fare for every trip, providing a benchmark for the other models. The baseline does not use any trip-specific information. By comparing subsequent models against it, we can determine whether incorporating trip characteristics meaningfully improves prediction accuracy.

### 2. Linear Regression: Distance Only

Uses straight-line distance as the sole predictor. The fitted relationship is:

`Predicted fare = 3.39 + 2.35 × distance (km)`

The intercept represents the estimated fare at zero distance, while the slope indicates that each additional kilometer is associated with an estimated $2.35 increase in fare. This model tests how much predictive power distance provides on its own and offers an interpretable benchmark for more complex models.

### 3. Linear Regression: All Features

Uses distance, coordinates, passenger count, and time-related variables. Categorical variables (hour, AM/PM, weekday, and year) are one-hot encoded using a scikit-learn pipeline, while numerical features are passed through unchanged. The pipeline is fitted on the training data and applied to the test data. Including these additional variables allows the model to capture differences in fares across locations and time periods that distance alone cannot explain.

### 4. Pretrained Hugging Face Neural Network

We used [ash001/nyc-taxi-fare-regression-ann](https://huggingface.co/ash001/nyc-taxi-fare-regression-ann), a pretrained PyTorch model designed for NYC taxi fare regression. The network uses categorical embeddings, standardized numerical inputs, two hidden layers of 200 and 100 units, ReLU activation, batch normalization, and dropout of 0.4. We first evaluated its original weights without additional training to establish how well the pretrained model performed on our dataset. We then fine-tuned the network on our training set, updating its existing weights rather than training a new network from scratch. This approach allows us to assess whether adapting a pretrained model to our data improves prediction accuracy. Unlike linear regression, the neural network can learn nonlinear relationships and interactions between input features.

Fine-tuning configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 512
- Epochs: 10
- Training objective: square root of mean squared error per batch

Training RMSE decreased from $4.019 to $3.860 over ten epochs, with minor fluctuations. This indicates that the network generally improved its fit to the training data. We evaluated the fine-tuned model on the same held-out test set as the other models to compare predictive performance; decreasing training error alone does not establish generalization.

## Results

| Model | Test RMSE ($) |
| --- | ---: |
| Baseline | 9.37 |
| Hugging Face (pretrained) | 4.14 |
| Linear regression (distance only) | 4.05 |
| Linear regression (all features) | 3.82 |
| **Hugging Face (fine-tuned)** | **3.54** |

The fine-tuned Hugging Face model performed best, reducing RMSE by approximately 62% relative to the baseline, 15% relative to the pretrained model, and 8% relative to the full linear regression model. Distance alone substantially improved predictions, while additional features and fine-tuning provided further gains.

### Predicted vs. Actual Fares

Predicted fares generally align with actual fares, particularly for lower-priced trips. Predictions are more dispersed for expensive trips, and the model tends to underestimate some high fares.

## Limitations and Future Improvements

- The data covers 2009–2015 and may not reflect current taxi prices or Uber surge pricing.
- Haversine distance measures straight-line distance rather than actual driving distance.
- Traffic, trip duration, tolls, and weather are not explicitly included.
- The fixed four-hour timestamp shift used to match the pretrained model does not account for seasonal daylight-saving changes.
- The neural network does not include year, despite historical fare changes.
- The pretrained model's training-data overlap with our test set has not been verified. Future work should use an independent dataset and a chronological test split to assess generalization.

## Conclusion & Next Steps

Distance is a strong predictor of NYC taxi fares, and linear regression provides a competitive and interpretable approach. Fine-tuning a pretrained neural network produced the lowest observed test RMSE ($3.54), although its improvement over full linear regression ($3.82) was relatively modest, about 7.5%. The results demonstrate the value of feature engineering, benchmarking, and adapting pretrained models to tabular regression tasks. It also raised a few questions and future steps that we believe are worth exploring:

### 1. Did pretraining actually help?

Our fine-tuned network outperformed linear regression, but we cannot yet say why. The improvement could come from the pretrained weights, which already encode patterns learned from other taxi rides, or simply from the fact that a neural network can model nonlinear relationships that linear regression cannot.

To separate these effects, we would train an identical network from scratch: the same architecture (embeddings, two hidden layers of 200 and 100 units, dropout of 0.4), the same optimizer, learning rate, batch size, and number of epochs, but with randomly initialized weights instead of the downloaded ones. Comparing the two on the same test set would show what pretraining contributes:

- If the from-scratch network performs about as well as the fine-tuned one, the gain over linear regression comes from the neural network itself, and pretraining added little.
- If the from-scratch network performs noticeably worse, or needs many more epochs to reach the same RMSE, the pretrained weights provided a useful starting point.

Because a single training run can vary, we would repeat both versions with several random seeds and compare the average test RMSE.

### 2. Adding year to the neural network

Fares changed substantially over our time period. In the full linear regression, trips in 2013–2015 cost about $2.10–$2.40 more than comparable trips in 2009, holding distance and other features constant, with the largest jump between 2012 and 2013. This is consistent with the NYC taxi fare increase in late 2012. The pretrained network does not use year at all, so it must treat a 2009 ride and a 2015 ride over the same distance as having the same expected fare. This means our model comparison slightly favors linear regression, and the network's errors likely include a systematic gap between earlier and later years.

We would add year information to the network in one of two ways:

- **A single indicator** for trips after the fare increase, which captures the main change with one extra input.
- **Year as a category**, using a new embedding like the existing ones for hour and weekday, which lets the model learn a separate effect for each year.

Either change adds inputs to the network's first layer. To keep the pretrained knowledge, we would copy the existing weights into the larger layer and start the weights for the new inputs at zero, so the model initially behaves exactly like the original and then learns how much year matters during fine-tuning. We would also check the result by comparing average errors by year before and after the change.

### 3. Airport trips and flat fares

Our predicted-vs-actual plot shows that the model is most accurate for low fares and tends to underestimate expensive trips. Our fare-vs-distance plot points to one likely cause: a horizontal band of fares around $50, which we believe reflects the flat fare between JFK airport and Manhattan. A flat fare does not depend on distance in the way metered fares do, so a model that relies mainly on distance will predict these trips poorly.

We would add features that let the models recognize airport trips directly:

- The distance from the pickup and dropoff points to each of the three major airports (JFK, LaGuardia, and Newark).
- An indicator for whether a trip starts or ends within a short distance of JFK, along with whether the other end is in Manhattan.

We would then compare test RMSE separately for airport and non-airport trips. If the new features mainly reduce errors on airport trips, it would confirm that flat fares are a major source of the remaining error. Because these features make the relationship between location and fare more complex, we would also test them with a gradient-boosted tree model, which handles this kind of rule-based pattern well and would serve as a strong additional benchmark.

### 4. Testing on future rides

We split our data randomly, so the training and test sets both contain rides from every year between 2009 and 2015. This tests how well the models predict new rides from the same period, but not how they would perform on rides from a later period, which is what a real fare-prediction tool would need to do.

We would instead use a chronological split: train on rides from 2009–2013 and test on rides from 2014–2015. We expect test RMSE to be higher under this split, especially for models without year information, because the test period has higher fares than most of the training data. The size of that increase would show how much our current results depend on the model having seen rides from the same years.

A chronological split would also address a limitation we could not resolve. We do not know exactly which rides the pretrained model was trained on, and if any of them appear in our test set, the pretrained model's results could be overstated. Testing on a time period separate from the pretrained model's training data, or on a newer dataset entirely, would give a more reliable measure of how well the model generalizes.


## Repository Structure and Usage

| File | Purpose |
| --- | --- |
| [`01_eda_1.ipynb`](01_eda_1.ipynb) | Data loading, cleaning, feature engineering, and exploratory analysis |
| [`02_modeling1.ipynb`](02_modeling1.ipynb) | Model training, fine-tuning, evaluation, and comparison |
| `figures/` | Visualizations generated by the notebooks |
| `README.md` | Project documentation |

Install the required Python libraries:

```bash
pip install kagglehub pandas numpy matplotlib scikit-learn torch huggingface_hub
```

Run the EDA notebook first, followed by the modeling notebook. Both notebooks download the dataset directly from Kaggle, and the modeling notebook downloads the pretrained network from Hugging Face.

- [Open EDA in Google Colab](https://colab.research.google.com/github/enz223/nyc_taxi_fare_prediction/blob/main/01_eda_1.ipynb)
- [Open modeling in Google Colab](https://colab.research.google.com/github/enz223/nyc_taxi_fare_prediction/blob/main/02_modeling1.ipynb)
