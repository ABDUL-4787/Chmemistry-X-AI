import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# Step 1: Load the data
data = pd.read_csv(r"C:\B.E AIML\Chemistry-AIML\DATA SET\DATA\Merged1.csv")

# Step 2: Encode categorical features
le_catalyst = LabelEncoder()
le_condition = LabelEncoder()

data['Catalyst'] = le_catalyst.fit_transform(data['Catalyst'])
data['Condition'] = le_condition.fit_transform(data['Condition'])

# Step 3: Define X (features) and y (target)
X = data[['Catalyst', 'Condition', 'Time(In min)', 'Wavelength']]
y = data['Absorbance']

# Step 4: Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train the model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Step 6: Predict on test data
pred = model.predict(X_test)

# Step 7: Evaluate model performance
mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)
mape = np.mean(np.abs((y_test - pred) / y_test)) * 100  # Mean Absolute Percentage Error

# Step 8: Print metrics
print(f"R² Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"MAPE: {mape:.2f}%")

# Step 9: Predict absorbance for a new sample (example)
new_sample = pd.DataFrame({
    'Catalyst': [le_catalyst.transform(['Catalyst-1'])[0]],
    'Condition': [le_condition.transform(['Light'])[0]],
    'Time(In min)': [45],
    'Wavelength': [500]
})
predicted_absorbance = model.predict(new_sample)[0]
print("\nPredicted Absorbance for new sample:", predicted_absorbance)

# Step 10: Visualize predicted vs actual
plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred, alpha=0.6, color='blue', edgecolor='k')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel("Actual Absorbance")
plt.ylabel("Predicted Absorbance")
plt.title("Predicted vs Actual Absorbance (Random Forest Model)")
plt.grid(True)
plt.show()
#3D Surface Plot — Absorbance vs Time & Wavelength
from mpl_toolkits.mplot3d import Axes3D

time_vals = np.linspace(30, 90, 10)
wavelength_vals = np.linspace(300, 800, 50)

T, W = np.meshgrid(time_vals, wavelength_vals)

inputs = pd.DataFrame({
    'Catalyst': le_catalyst.transform(['Catalyst-1'])[0],
    'Condition': le_condition.transform(['Light'])[0],
    'Time(In min)': T.ravel(),
    'Wavelength': W.ravel()
})

Z = model.predict(inputs).reshape(T.shape)

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(W, T, Z, cmap='viridis')
ax.set_xlabel('Wavelength (nm)')
ax.set_ylabel('Time (min)')
ax.set_zlabel('Absorbance')
ax.set_title('Predicted Absorbance Surface (Catalyst-1, Light)')
plt.show()

#Line Plot — Absorbance vs Wavelength (Experimental Trends)
# Example: predict absorbance for Catalyst-1, Light, 60 min across 300–800 nm
wavelengths = np.arange(300, 801, 5)
sample_data = pd.DataFrame({
    'Catalyst': le_catalyst.transform(['Catalyst-1'])[0],
    'Condition': le_condition.transform(['Light'])[0],
    'Time(In min)': 60,
    'Wavelength': wavelengths
})

predicted = model.predict(sample_data)

plt.figure(figsize=(8,5))
plt.plot(wavelengths, predicted, color='blue', label='Predicted Absorbance')
plt.xlabel("Wavelength (nm)")
plt.ylabel("Absorbance")
plt.title("Predicted Absorbance Spectrum (Catalyst-1, Light, 60 min)")
plt.legend()
plt.grid(True)
plt.show()

#Use the ML Model to Predict Absorbance Trends
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

wavelengths = np.arange(300, 801, 5)
times = [30, 60, 90]
conditions = ['Light', 'Dark']

for cond in conditions:
    plt.figure(figsize=(8,5))
    for catalyst in ['Catalyst-1', 'Catalyst-2']:
        preds = []
        for t in times:
            sample = pd.DataFrame({
                'Catalyst': [le_catalyst.transform([catalyst])[0]] * len(wavelengths),
                'Condition': [le_condition.transform([cond])[0]] * len(wavelengths),
                'Time(In min)': [t] * len(wavelengths),
                'Wavelength': wavelengths
            })
            predicted = model.predict(sample)
            plt.plot(wavelengths, predicted, label=f"{catalyst} - {t}min")

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Predicted Absorbance")
    plt.title(f"Absorbance Spectrum Under {cond}")
    plt.legend()
    plt.show()
#Quantitative Comparison
results = []
for catalyst in ['Catalyst-1', 'Catalyst-2']:
    for cond in ['Light', 'Dark']:
        for t in [30, 60, 90]:
            sample = pd.DataFrame({
                'Catalyst': [le_catalyst.transform([catalyst])[0]] * 101,
                'Condition': [le_condition.transform([cond])[0]] * 101,
                'Time(In min)': [t] * 101,
                'Wavelength': np.linspace(300, 800, 101)
            })
            mean_abs = model.predict(sample).mean()
            results.append([catalyst, cond, t, mean_abs])

df_results = pd.DataFrame(results, columns=["Catalyst", "Condition", "Time", "Avg Absorbance"])
print(df_results)
