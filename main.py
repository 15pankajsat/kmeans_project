import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data.csv")

# Select features
X = df[['Age', 'Income']]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Model
kmeans = KMeans(n_clusters=3)

# Train + Predict
df['Cluster'] = kmeans.fit_predict(X_scaled)

print(df)

# Visualization
plt.scatter(df['Age'], df['Income'], c=df['Cluster'])
plt.xlabel("Age")
plt.ylabel("Income")
plt.show()