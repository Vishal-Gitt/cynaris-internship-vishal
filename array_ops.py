import numpy as np


array_1d = np.array([1, 2, 3])
array_2d = np.array([[1, 2, 3], [4, 5, 6]])
array_3d = np.arange(1, 25).reshape(2, 3, 4)

# Check the number of elements along each axis.
assert array_1d.shape == (3,)
assert array_2d.shape == (2, 3)
assert array_3d.shape == (2, 3, 4)

print("1D shape:", array_1d.shape)
print("2D shape:", array_2d.shape)
print("3D shape:", array_3d.shape)

# Broadcasting adds the same three offsets to each row.
column_offsets = np.array([10, 20, 30])
print("\nBroadcasting a 1D array across both rows:")
print(array_2d + column_offsets)

# A vectorized operation squares each element at once.
print("\nElement-by-element squaring:")
print(array_2d ** 2)

# Shapes (2, 3) and (3, 2) produce a (2, 2) matrix.
matrix_product = array_2d @ array_2d.T
assert matrix_product.shape == (2, 2)
print("\nMatrix multiplication:")
print(matrix_product)
print("Product shape:", matrix_product.shape)
