"""Independent study-time statistics mini-lab."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

print("=== NORMAL CASE: EIGHT PAIRED OBSERVATIONS ===")
print("Study hours:", hours.tolist())
print("Quiz marks:", marks.tolist())
print(f"Mean hours: {hours.mean():.4f}")
print(f"Median hours: {np.median(hours):.4f}")
print(f"Population variance (ddof=0): {hours.var(ddof=0):.4f}")
print(f"Sample variance (ddof=1): {hours.var(ddof=1):.4f}")
print(f"Population standard deviation: {hours.std(ddof=0):.4f}")
print(f"Dot product [2, 3] · [4, 5]: {np.dot([2, 3], [4, 5]):.4f}")
print(f"Population covariance: {np.cov(hours, marks, ddof=0)[0, 1]:.4f}")
corr = np.corrcoef(hours, marks)[0, 1]
print(f"Pearson correlation: {corr:.4f}")

print("\n=== OUTLIER CASE: REPLACE 5.0 HOURS WITH 25.0 ===")
outlier_hours = hours.copy()
outlier_hours[-1] = 25.0
print(f"Original mean / median / population variance: "
      f"{hours.mean():.4f} / {np.median(hours):.4f} / {hours.var():.4f}")
print(f"Outlier mean / median / population variance: "
      f"{outlier_hours.mean():.4f} / {np.median(outlier_hours):.4f} / {outlier_hours.var():.4f}")

print("\n=== CONSTANT-VECTOR BOUNDARY CASE ===")
constant = np.full(8, 5.0)
print(f"Constant vector: {constant.tolist()}")
print(f"Standard deviation: {constant.std():.4f}")
if constant.std() == 0 or marks.std() == 0:
    print("Correlation with a constant vector: undefined (zero standard deviation).")
else:
    print(f"Correlation: {np.corrcoef(constant, marks)[0, 1]:.4f}")

print("\n=== GRADIENT DESCENT: IDENTICAL START FOR EACH RATE ===")
x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
rates = [0.01, 0.05, 0.1]
iterations = 50
histories = {}

for rate in rates:
    w = 0.0
    losses = []
    for step in range(iterations + 1):
        loss = np.mean((w * x - y) ** 2)
        losses.append(loss)
        if step < iterations:
            gradient = 2 * np.mean(x * (w * x - y))
            w -= rate * gradient
    histories[rate] = losses
    print(f"Learning rate {rate:.2f}: initial loss={losses[0]:.6f}, "
          f"final loss={losses[-1]:.6f}, final weight={w:.6f}")

plt.figure(figsize=(8, 5))
for rate, losses in histories.items():
    plt.plot(range(iterations + 1), losses, label=f"learning rate = {rate}")
plt.xlabel("Iteration")
plt.ylabel("Mean squared error loss")
plt.title("Gradient Descent: Loss vs Iteration")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plot_path = OUT / "loss_vs_iteration.png"
plt.savefig(plot_path, dpi=150)
print(f"Loss plot saved to: {plot_path.name}")

# A simple machine-readable record of the loss histories.
with (OUT / "loss_history.csv").open("w", encoding="utf-8") as f:
    f.write("iteration,lr_0.01,lr_0.05,lr_0.1\n")
    for i in range(iterations + 1):
        f.write(f"{i},{histories[0.01][i]:.10f},{histories[0.05][i]:.10f},{histories[0.1][i]:.10f}\n")
