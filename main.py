#PCA- Principle Component Analysis
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
target = data["target"]
data = pd.DataFrame(data["data"], columns = data["feature_names"])
print(data.info())
print(data.head())

#First step is Scaling
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
scaler.fit(data)
scaledData = scaler.transform(data)
print(scaledData)

from sklearn.decomposition import PCA
pca = PCA(n_components = 2)
pca.fit(scaledData)
newData = pca.transform(scaledData)

print("actual data: m", scaledData.shape)
print("transformed data: ",newData.shape)

plt.figure(figsize = (8,8))
plt.scatter(newData[:,0], newData[:,1], c = target)
plt.xlabel("First Principle Component")
plt.ylabel("Second Principle Component")
plt.show()