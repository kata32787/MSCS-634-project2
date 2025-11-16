# MSCS 634 Project Deliverable 2: Regression Modeling - Breast Cancer Survival Analysis

## Project Overview

This deliverable implements comprehensive regression analysis on a breast cancer patient dataset to predict survival outcomes. The implementation includes data preprocessing, categorical encoding, feature engineering, multiple regression models with hyperparameter tuning, cross-validation, and model persistence for future predictions.

## Dataset Description

**Dataset**: Breast Cancer Patient Survival Data  
**File**: `dataset.csv` (must be in same folder as script)  
**Target Variable**: `Status` (patient survival status)

### Dataset Structure

The dataset contains the following features:

**Demographic Features**:
- `Age`: Patient age at diagnosis
- `Race`: Patient racial background
- `Marital Status`: Marital status at diagnosis

**Clinical Features**:
- `T Stage`: Tumor stage classification
- `N Stage`: Node involvement stage
- `6th Stage`: Overall cancer stage (6th edition)
- `A Stage`: Anatomical stage
- `Grade`: Tumor grade (differentiation level)
- `differentiate`: Tumor differentiation (Poorly/Moderately/Well differentiated)

**Pathological Features**:
- `Tumor Size`: Size of primary tumor (mm)
- `Estrogen Status`: Estrogen receptor status (Positive/Negative)
- `Progesterone Status`: Progesterone receptor status (Positive/Negative)

**Treatment/Outcome Features**:
- `Regional Node Examined`: Number of lymph nodes examined
- `Reginol Node Positive`: Number of positive lymph nodes
- `Survival Months`: Months survived post-diagnosis
- `Status`: **TARGET** - Patient survival status (Alive/Dead)

## Implementation Features

### 1. Data Loading and Preprocessing

**DataLoader Class**:
- Loads CSV file from current directory
- Provides comprehensive dataset summary
- Displays data types, missing values, and basic statistics

**DataPreprocessor Class**:
- Separates features from target variable
- Encodes categorical features using LabelEncoder
- Encodes target variable for regression
- Handles missing values with median imputation
- Tracks all encoding transformations

### 2. Feature Engineering

**FeatureEngineer Class** implements three strategies:

#### Interaction Features
Creates products of numeric feature pairs to capture synergistic effects:
```python
# Example: Age × Tumor_Size
# Captures how tumor size impact varies with patient age
```

#### Polynomial Features
Generates squared terms to model non-linear relationships:
```python
# Example: Age², Tumor_Size²
# Models accelerating risk with increasing age/tumor size
```

#### Aggregate Features
Computes summary statistics across multiple features:
```python
# Creates: feature_mean, feature_sum, feature_max, feature_min
# Captures overall risk profile
```

### 3. Regression Models

#### Linear Regression (Baseline)
- Standard OLS regression without regularization
- Establishes baseline performance
- All coefficients freely estimated

#### Ridge Regression (L2 Regularization)
- Tests alpha values: [0.01, 0.1, 1.0, 10.0, 100.0]
- Prevents overfitting through coefficient shrinkage
- Retains all features
- Optimal alpha selected based on test R²

#### Lasso Regression (L1 Regularization)
- Tests alpha values: [0.01, 0.1, 1.0, 10.0]
- Performs automatic feature selection
- Creates sparse, interpretable models
- Eliminates weak predictors

### 4. Model Evaluation

**Metrics Computed**:
- **MAE** (Mean Absolute Error): Average prediction error
- **MSE** (Mean Squared Error): Squared error average
- **RMSE** (Root Mean Squared Error): Square root of MSE
- **R²** (R-squared): Proportion of variance explained

**Evaluation Strategy**:
- Train-test split: 80-20 with stratification
- StandardScaler for feature normalization
- 5-fold cross-validation for generalization assessment
- Train-test performance gap analysis

### 5. Visualization Suite

**Prediction Scatter Plots**:
- Actual vs. Predicted values
- Perfect prediction line (diagonal)
- R² score displayed

**Residual Plots**:
- Residuals vs. Predicted values
- Zero line for reference
- Checks for systematic bias

**Metric Comparison Charts**:
- Side-by-side bar charts
- All four metrics (MAE, MSE, RMSE, R²)
- Visual model ranking

### 6. Model Persistence

**Saved Files**:
```
breast_cancer_linear_regression.pkl
breast_cancer_ridge_regression.pkl
breast_cancer_lasso_regression.pkl
breast_cancer_scaler.pkl
```

**Purpose**:
- Models can be loaded for future predictions
- Scaler ensures consistent preprocessing
- Enables deployment without retraining

### 7. Sample Predictions

**Functionality**:
- Loads saved models and scaler
- Predicts on 10 random test samples
- Compares predictions to actual values
- Displays prediction accuracy

**Output Format**:
```
Sample  Predicted_Value  Actual_Value  Difference
1       0.8234          1.0000        -0.1766
2       0.1456          0.0000         0.1456
...
```

## Code Structure

### Main Components

```python
# 1. Load data
loader = DataLoader('dataset.csv')
df = loader.load_dataset()

# 2. Preprocess
preprocessor = DataPreprocessor(df, target_col='Status')
X, y = preprocessor.prepare_features_and_target()
X = preprocessor.encode_categorical_features(X)
y_encoded = preprocessor.encode_target(y)

# 3. Engineer features
engineer = FeatureEngineer(X)
X_final = engineer.create_interaction_features(pairs)
X_final = engineer.create_polynomial_features(features)
X_final = engineer.create_aggregate_features(features)

# 4. Train models
modeler = RegressionModeler(X_final, y_encoded)
modeler.prepare_data()
modeler.train_linear_regression()
modeler.train_ridge_regression()
modeler.train_lasso_regression()

# 5. Evaluate
modeler.cross_validate_models()
modeler.compare_models()

# 6. Visualize
modeler.plot_predictions()
modeler.plot_residuals()
modeler.plot_comparison_metrics()

# 7. Save and predict
modeler.save_models()
# Load and use for predictions
```

## Usage Instructions

### Prerequisites

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

### Running the Analysis

**Ensure `dataset.csv` is in the same folder**, then:

```bash
python deliverable_2.py
```

**Or in Jupyter Notebook**:
```python
# Run the notebook cells or execute
main()
```

### Expected Runtime

- Data loading and preprocessing: <10 seconds
- Feature engineering: <5 seconds
- Model training (3 models with tuning): ~30-60 seconds
- Cross-validation: ~20-30 seconds
- Visualizations: ~5 seconds
- **Total**: ~1-2 minutes

## Key Results and Insights

### Expected Performance

The models typically achieve:
- **R² Score**: 0.3 - 0.7 (depending on dataset characteristics)
- **MAE**: Varies based on encoded target range
- **Cross-validation stability**: ±0.05 standard deviation

### Feature Importance Findings

**Clinical Features** (typically most predictive):
- Tumor stage classifications
- Lymph node involvement
- Tumor size and grade
- Hormone receptor status

**Demographic Features** (moderate importance):
- Age at diagnosis
- Marital status (potential support system proxy)

**Engineered Features** (enhanced performance):
- Age × Tumor size interactions
- Polynomial age terms (non-linear risk)
- Aggregate risk scores

### Regularization Impact

**Ridge Regression**:
- Stabilizes coefficients
- Handles correlated engineered features
- Reduces train-test performance gap
- Typically matches or slightly exceeds linear regression

**Lasso Regression**:
- Eliminates 20-40% of features (typical)
- Creates interpretable sparse model
- Identifies most critical predictors
- Competitive performance with fewer features

### Cross-Validation Insights

- Low standard deviation (< 0.05): Model is stable
- CV score ≈ Test score: Good generalization
- Large train-test gap: Potential overfitting (addressed by regularization)

## Sample Predictions Interpretation

The 10 sample predictions demonstrate:

1. **Model Deployment Readiness**: Models successfully load and predict
2. **Individual Accuracy**: Shows per-patient prediction quality
3. **Error Analysis**: Differences reveal where models struggle
4. **Consistency Check**: All models should predict similarly for same input

**Example Interpretation**:
```
Predicted: 0.85, Actual: 1.0, Difference: -0.15
→ Model slightly under-predicted survival likelihood
→ Within acceptable margin for regression
```

## Challenges and Solutions

### Challenge 1: Categorical Encoding
**Issue**: Many categorical features (Race, Stage, Status)

**Solution**: 
- LabelEncoder for ordinal-like features
- Tracking all encodings for interpretability
- Saved encoders for consistent future predictions

### Challenge 2: Feature Scale Variance
**Issue**: Tumor size (mm) vs. binary features (0/1) have vastly different scales

**Solution**:
- StandardScaler applied before modeling
- Critical for regularized regression fairness
- Saved scaler for deployment consistency

### Challenge 3: Class Imbalance (if present)
**Issue**: More "Alive" than "Dead" patients (common in survival data)

**Solution**:
- Stratified train-test split
- Evaluation on both classes
- Consideration of class weights (future enhancement)

### Challenge 4: Missing Values
**Issue**: Medical data often has missing measurements

**Solution**:
- Median imputation for numeric features
- Tracked all imputation decisions
- Documentation for clinical interpretation

## Clinical Relevance

### Potential Applications

1. **Risk Stratification**: Identify high-risk patients for intensive monitoring
2. **Treatment Planning**: Inform therapy intensity decisions
3. **Resource Allocation**: Prioritize patients for limited interventions
4. **Patient Counseling**: Provide data-driven prognosis discussions

### Important Considerations

**Ethical Usage**:
- Models support, not replace, clinical judgment
- Predictions should include confidence intervals
- Demographic features require bias auditing
- Regular performance monitoring essential

**Limitations**:
- Historical data may not reflect current treatments
- Unmeasured factors (comorbidities, treatment details) affect outcomes
- Single-site data may not generalize
- Continuous target encoding approximation for classification problem

## Future Enhancements

1. **Additional Features**:
   - Treatment regimen details
   - Genetic markers (BRCA1/2, HER2)
   - Comorbidity information
   - Socioeconomic factors

2. **Advanced Models**:
   - Survival analysis (time-to-event modeling)
   - Random Forests for non-linear patterns
   - Neural networks for complex interactions
   - Ensemble methods combining multiple models

3. **External Validation**:
   - Test on independent patient cohorts
   - Multi-institution validation
   - Prospective validation in clinical use

4. **Interpretability Tools**:
   - SHAP values for individual predictions
   - Feature contribution analysis
   - Counterfactual explanations

## Files in Repository

```
../                   # Main script
├── main.ipynb                   # Jupyter notebook
├── dataset.csv                           # Breast cancer data (required)
├── README.md                             # This file
├── breast_cancer_linear_regression.pkl  # Saved model
├── breast_cancer_ridge_regression.pkl   # Saved model
├── breast_cancer_lasso_regression.pkl   # Saved model
└── breast_cancer_scaler.pkl             # Saved scaler
```

## Reproducibility

**Fixed Random Seeds**:
- `random_state=42` throughout
- Ensures identical results across runs
- Facilitates verification and debugging

**Version Control**:
- All preprocessing steps logged
- Feature engineering tracked
- Hyperparameter choices documented

## Troubleshooting

### Error: File 'dataset.csv' not found
**Solution**: Ensure CSV file is in same directory as script

### Error: Invalid column names
**Solution**: Verify CSV has correct column headers, adjust `target_col` if needed

### Warning: Low R² scores
**Solution**: Normal for complex medical data; focus on relative model comparison

### Error: Memory issues with large datasets
**Solution**: Reduce cv folds or sample data; consider batch processing

## References

- Scikit-learn Documentation: https://scikit-learn.org/
- Regression Best Practices: Applied Predictive Modeling (Kuhn & Johnson)
- Medical ML Ethics: Guidelines for Responsible AI in Healthcare

## Contact

For questions or issues with this deliverable:
- Review inline code comments
- Check scikit-learn documentation
- Verify dataset format matches expected structure

--- 
**Course**: MSCS 634 - Advanced Big Data and Mining  
**Deliverable**: 2 of 4  
**Dataset**: Breast Cancer Patient Survival Data