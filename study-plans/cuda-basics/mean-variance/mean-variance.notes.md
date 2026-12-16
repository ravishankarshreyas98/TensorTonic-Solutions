- Need to clearly understand when to add synchronization and when to not add
- In `variance_kernel`:

**cpp**

```
__powf((input[global_tidx] - *mean_out), 2.0)

```

Use code with caution.

- **The issue:** `__powf(x, y)` is computed using `exp2f(y * log2f(x))`. Because `log2f` is undefined for negative numbers, if `input[global_tidx] - *mean_out` is negative, `__powf` can return `NaN` (Not a Number).
- So plainly square it instead a*a
- There is no synchronization across all the blocks.. you need to use kernel boundary for this kind of functionality. You don't need cudaDeviceSynchronize(). The kernel boundary will ensure that all threads of all blocks have exited.