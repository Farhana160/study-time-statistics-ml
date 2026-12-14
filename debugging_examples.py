"""Small debugging and best-practice demonstrations from Sheet 5."""
import numpy as np

print("=== 1. VECTOR SHAPES ===")
v = np.array([10, 20])
column = v.reshape(2, 1)
print("Vector shape:", v.shape)
print("Column shape:", column.shape)
print("They contain the same values but have different shapes.")

print("\n=== 2. MATRIX MULTIPLICATION ===")
a = np.array([[1, 2], [0, 3]])
b = np.array([[4, 1], [2, 5]])
print("Element-wise a * b:")
print(a * b)
print("Matrix product a @ b:")
print(a @ b)
print("Expected matrix product: [[8, 11], [6, 15]]")

print("\n=== 3. OUTLIER AND CORRELATION CHECK ===")
hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])
print("Original Pearson correlation:", round(np.corrcoef(hours, marks)[0, 1], 4))
hours_with_outlier = hours.copy()
hours_with_outlier[-1] = 25.0
print("Correlation after changing last hour to 25:", round(np.corrcoef(hours_with_outlier, marks)[0, 1], 4))
print("Check paired rows and investigate unusual observations before interpreting correlation.")

print("\n=== 4. GRADIENT DESCENT FIRST-STEP CHECK ===")
x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
w = 0.0
rate = 0.05
gradient = 2 * np.mean(x * (w * x - y))
new_w = w - rate * gradient
print("Initial weight:", w)
print("Gradient at initial weight:", round(gradient, 6))
print("Weight after first update:", round(new_w, 6))
print("Hand check: gradient = -56/3; updated weight = 0.933333...")

print("\n=== 5. CONSTANT-VECTOR CORRELATION ===")
constant = np.full(8, 5.0)
if constant.std() == 0:
    print("Correlation is undefined: standard deviation is zero.")
else:
    print(np.corrcoef(constant, marks)[0, 1])
