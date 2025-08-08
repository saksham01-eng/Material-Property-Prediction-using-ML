# Melting Point Prediction of Organic Substances

This project predicts the melting point (in Kelvin) of organic substances using their physical and chemical properties. It leverages machine learning (Random Forest Regression) and cheminformatics (RDKit) to build a predictive model from a dataset of organic compounds.

## Features Used

The model uses the following features for prediction:
- `molecular_weight`: Molecular weight of the compound
- `logP`: Partition coefficient (logP)
- `heat_of_fusion`: Heat of fusion
- `heat_of_vaporization`: Heat of vaporization
- `critical_temperature`: Critical temperature
- `critical_pressure`: Critical pressure

## Dataset

The dataset used is:  
**physical_chemical_properties_of_organic_substances.csv**  
It must contain the above features and the target column `melting_point_K` (melting point in Kelvin), as well as a `smiles` column for molecular structure.

## Workflow

1. **Data Loading & Cleaning**
   - Loads the CSV dataset.
   - Drops rows with missing melting point or SMILES.
   - Removes duplicates and resets the index.

2. **Feature Selection**
   - Selects relevant features and drops rows with missing values in these columns.

3. **Model Training**
   - Splits the data into training and test sets (80/20).
   - Trains a `RandomForestRegressor` on the training data.

4. **Evaluation**
   - Evaluates the model using Mean Absolute Error (MAE), Mean Squared Error (MSE), and R² score.
   - Plots a scatter plot comparing actual vs. predicted melting points.

5. **Model Saving & Prediction**
   - Saves the trained model as `melting_point_K.pkl` using `joblib`.
   - Demonstrates loading the model and making a sample prediction.

## Usage

### Requirements

- Python 3.x
- pandas
- scikit-learn
- matplotlib
- rdkit
- joblib

Install dependencies with:
```sh
pip install pandas scikit-learn matplotlib joblib
# For RDKit, use conda:
conda install -c conda-forge rdkit
```

### Running the Model

1. Place your dataset at the specified path or update the path in `model.py`.
2. Run the script:
   ```sh
   python model.py
   ```
3. The script will output model evaluation metrics and display a plot.

### Making Predictions

To predict the melting point for a new compound, use:
```python
prediction = loaded_model.predict([[molecular_weight, logP, heat_of_fusion, heat_of_vaporization, critical_temperature, critical_pressure]])
```
Example:
```python
prediction = loaded_model.predict([[100, 500, 10, 700, 200, 2.5]])
```

## File Structure

```
project/
│
├── model.py
├── physical_chemical_properties_of_organic_substances.csv
├── melting_point_K.pkl
└── README.md
```

## License

This project is for educational and research purposes only.

## Author