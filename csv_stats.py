from pathlib import Path

import numpy as np


csv_path = Path(__file__).with_name("iris.csv")
column_names = ("sepal length", "sepal width", "petal length", "petal width")

# Skip the header and read the four numeric columns. Species is text.
measurements = np.genfromtxt(
    csv_path,
    delimiter=",",
    skip_header=1,
    usecols=(0, 1, 2, 3),
)

# axis=0 calculates a separate statistic for each column.
means = np.mean(measurements, axis=0)
standard_deviations = np.std(measurements, axis=0)

# Each column is a measurement variable, and each row is a flower.
correlations = np.corrcoef(measurements, rowvar=False)

print("Data shape:", measurements.shape)
print("Column order:", ", ".join(column_names))
print("Mean by column:", np.round(means, 3))
print("Population standard deviation by column:", np.round(standard_deviations, 3))
print("\nPearson correlation matrix:")
print(np.round(correlations, 3))
