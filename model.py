import pandas as pd 
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error , r2_score,mean_squared_error
import matplotlib.pyplot as plt



df = pd.read_csv(r"C:\Users\LENOVO\Downloads\physical_chemical_properties_of_organic_substances.csv")
df.head()
df.columns

df = df.dropna(subset=['melting_point_K','smiles'])
df = df.drop_duplicates()
df = df.reset_index(drop=True)

print(df.shape)


    
features = [
    'molecular_weight',
    'logP',
    'heat_of_fusion',
    'heat_of_vaporization',
    'critical_temperature',
    'critical_pressure'
]

data = df[features + ['melting_point_K']].dropna()




x  = data[features]
y =  data['melting_point_K']

X_train , X_test , y_train , y_test = train_test_split(x,y,test_size=0.2, random_state=42)

model = RandomForestRegressor()
model.fit(X_train, y_train)
y_predict = model.predict(X_test)


mae = mean_absolute_error(y_test,y_predict)
mse = mean_squared_error(y_test , y_predict)
accuracy = r2_score(y_test, y_predict)
print( " The mean absolute error :",mae)
print( " The mean_squared_error :",mse )
print( " The accuracy of the model is ", accuracy )




print(df.describe())
plt.figure(figsize=(10, 6))

plt.scatter(range(len(y_test)), y_test, color='red', label='Actual', alpha=0.7, marker='o')

# Plot predicted values
plt.scatter(range(len(y_predict)), y_predict, color='blue', label='Predicted', alpha=0.7, marker='x')

plt.xlabel('Sample Index')
plt.ylabel('Melting Point (°C)')
plt.title('Comparison of Actual vs Predicted Melting Points')
plt.legend()
plt.grid(True)
plt.show()

import joblib as jb
jb.dump(model,'melting_point_K.pkl')
loaded_model = jb.load("melting_point_K.pkl")
prediction = loaded_model.predict([[100, 500, 10, 700, 200, 2.5]])


