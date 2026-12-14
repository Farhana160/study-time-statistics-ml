# Week 02 — Mathematics & Statistics for Machine Learning

## Purpose and limitations
This project explores descriptive statistics for eight fictional daily study-hour observations paired with fictional quiz marks. It demonstrates variance conventions, vector dot products, covariance, Pearson correlation, outlier sensitivity, a constant-vector boundary case, and gradient descent. The data are synthetic and are not evidence that study time causes higher marks. Eight observations are too few to support broad conclusions.

## Folder contents
- `plan.md` — inputs, expected outputs, execution order and dependencies.
- `study_time_statistics.py` — independent mini-lab implementation.
- `sheet3_walkthrough/` — separate reproductions of the supplied Sheet 3 examples.
- `outputs/independent_output.txt` — captured actual output from the independent script.
- `outputs/sheet3_output.txt` — captured output from the Sheet 3 walkthrough scripts.
- `outputs/loss_vs_iteration.png` — generated loss plot.
- `outputs/loss_history.csv` — loss at each iteration and learning rate.
- `test_report.md` — test cases and results.

## Data provenance
The eight study-hour values and paired quiz marks are self-created fictional teaching data based on the assignment's suggested example. No external dataset or personal student records are used.

## Variance convention
Population variance uses denominator `n` (`numpy.var(..., ddof=0)`). Sample variance uses denominator `n-1` (`numpy.var(..., ddof=1)`). The reported standard deviation is the population standard deviation.

## Environment and dependencies
- Python 3.10 or newer
- NumPy
- Matplotlib

Create and activate a virtual environment:

### Windows PowerShell
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install numpy matplotlib
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
```

## Correct execution order
Run commands from the `week-02` folder.

1. Reproduce Sheet 3 examples:
```bash
python sheet3_walkthrough/lesson.py
python sheet3_walkthrough/statistics_workshop.py
python sheet3_walkthrough/learn_one_weight.py
```
2. Run the independent task:
```bash
python study_time_statistics.py
```
3. Inspect the `outputs/` folder for the saved plot, CSV loss history and captured output evidence.

The walkthrough files use NumPy only. The independent script uses NumPy and Matplotlib.

## Key observations
1. Population and sample variance differ because their denominators are `n` and `n-1`.
2. Replacing one daily value with 25 hours strongly affects the mean and variance; the median is more resistant. Since a day has only 24 hours, 25 daily hours is invalid under the stated unit and should be treated as a deliberate boundary/outlier test, not a real observation.
3. A constant vector has zero standard deviation, so Pearson correlation involving it is undefined. The script handles this without dividing by zero.
4. Gradient descent rates are compared from the same initial weight and on the same objective. Use the saved loss history and plot to assess convergence.

## Interpretation and limitations
The paired sample may show positive linear association, but correlation does not establish causation. The sample is fictional, small, and selected for teaching. The outlier example illustrates sensitivity of mean and variance; it does not justify automatically deleting unusual observations.


## Common pitfalls and debugging best practices (Sheet 5)

Run the additional demonstrations with:
```bash
python debugging_examples.py
```

- **Vector shapes:** `(2,)` and `(2, 1)` are different shapes. Inspect `.shape` and reshape explicitly when a column vector is required.
- **Matrix operations:** NumPy `*` performs element-wise multiplication; `@` performs matrix multiplication. Check dimensions and verify one entry manually.
- **Descriptive statistics:** Sort conceptually before finding the median, check missing values, and state whether variance uses denominator `n` (population) or `n-1` (sample).
- **Correlation:** Keep paired observations aligned and inspect unusual values. A high correlation can be affected by outliers or common trends; it does not establish causation.
- **Gradient descent:** Do not reset the weight inside the update loop or subtract the loss instead of its gradient. Recompute the gradient from the current weight and verify the first update by hand.
- **Errors:** Distinguish syntax, runtime, logic and environment errors. Read the final exception type/message and inspect the failing line before changing anything. Make one controlled correction and rerun the original test.

The debugging script demonstrates vector shapes, element-wise versus matrix multiplication, the effect of an outlier on correlation, a hand-checkable gradient step, and undefined correlation for a constant vector.
