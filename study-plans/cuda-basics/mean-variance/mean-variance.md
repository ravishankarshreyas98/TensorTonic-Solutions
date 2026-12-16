# Mean and Variance

The **mean** describes the center of a set of values. The **variance** measures how far the values spread around that center. Two arrays can have the same mean and very different spreads.

## Measuring spread around the mean

The arrays $[4,4,4]$ and $[1,4,7]$ both have a mean of four. In the first array, every value equals the mean. In the second, two values lie three units away from it.

| Value | Difference from the mean | Squared difference |
| --- | --- | --- |
| 1 | −3 | 9 |
| 4 | 0 | 0 |
| 7 | 3 | 9 |

The differences add up to zero because the values on opposite sides of the mean cancel. Squaring the differences makes both contribute positively to the spread.

## Population variance

This problem treats the array as the entire population. Its variance is the average of the squared differences across all $N$ entries, including entries equal to the mean.

$$
\sigma^2=\frac{9+0+9}{3}=6
$$

The divisor $N-1$ appears when estimating population variance from a sample. Here, even an array with one value has a well-defined variance of zero because that value equals its own mean.

## Why block averages can be misleading

CUDA blocks may cover different numbers of values. Consider one group containing $[2,4,6]$ and another containing only $[12]$. Their means are four and twelve.

Averaging the two means gives eight. That gives the single value in the second group as much weight as all three values in the first group combined. The mean across all four entries is six.

$$
\mu=\frac{3\cdot4+1\cdot12}{4}=6
$$

Variance also depends on the center used for comparison. The second group has zero variance on its own, yet its single value is six units away from the overall mean. Its squared difference of 36 contributes to the variance of the full array.

## Why small differences can disappear

Adding the same constant to every value shifts the mean by that constant and leaves the spread unchanged. The arrays $[1,4,7]$ and $[10001,10004,10007]$ both have variance six.

One common formula for variance subtracts the square of the mean from the mean of the squares. For the shifted array, both quantities are close to 100 million.

In floating-point arithmetic, subtracting two large, nearly equal rounded quantities can lose much of that small difference. This makes variance especially sensitive to rounding when values are close together but far from zero.