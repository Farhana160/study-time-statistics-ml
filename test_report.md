# Test report

Results below are populated by running `study_time_statistics.py` with the documented inputs.

| Case ID | Input | Expected behavior | Actual behavior | Result |
|---|---|---|---|---|
| T01 | Eight paired study-hour and mark values | Correct summary statistics and paired covariance/correlation | See `outputs/independent_output.txt` | Executed; see captured output |
| T02 | Dot vectors `[2, 3]`, `[4, 5]` | Dot product equals 23 | See output file | Executed; see captured output |
| T03 | Replace 5.0 hours with 25.0 | Mean and variance increase; median is less affected | See output file | Executed; see captured output |
| T04 | Constant vector `[5,5,5,5,5,5,5,5]` | Standard deviation is zero; correlation is undefined | See output file | Executed; see captured output |
| T05 | Gradient descent rates 0.01, 0.05, 0.1 | Compare losses from the same initial weight | See output file and plot | Executed; see captured output |

## Manual cross-checks
- Mean: add the eight hour values and divide by 8.
- Population variance: add squared deviations from the mean and divide by 8.
- First gradient step: at `w=0`, `x=[1,2,3]`, `y=[2,4,6]`, gradient is `2 * mean(x * (w*x-y)) = -56/3`. At learning rate 0.05, the first updated weight is `0 - 0.05*(-56/3) = 0.933333...`.
