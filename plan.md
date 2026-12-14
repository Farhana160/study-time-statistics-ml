# Mini-lab plan

## Input
- Eight fictional daily study-hour values: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`.
- Paired fictional quiz marks: `[42, 48, 55, 62, 68, 74, 81, 88]`.
- Small dot-product vectors: `[2, 3]` and `[4, 5]`.
- Gradient-descent example: `x=[1, 2, 3]`, `y=[2, 4, 6]`, initial weight `0.0`, rates `0.01`, `0.05`, `0.1`.

## Expected output
- Mean, median, population variance (`ddof=0`), sample variance (`ddof=1`), and population standard deviation.
- Dot product, population covariance, and Pearson correlation.
- Outlier comparison after replacing the final study-hour value `5.0` with `25.0`.
- A clear undefined-correlation result for a constant vector.
- Loss histories and a loss-versus-iteration plot for all three learning rates.

## Order of operations
1. Run the original Sheet 3 walkthrough unchanged.
2. Run the independent eight-observation statistics calculation.
3. Run boundary tests (outlier and constant vector).
4. Run gradient descent from the same initial weight for each rate.
5. Save actual console output, test report, and plot.

## Dependencies
Python 3.10+ and NumPy; Matplotlib is required only to generate the loss plot. No external dataset or network download is required.
