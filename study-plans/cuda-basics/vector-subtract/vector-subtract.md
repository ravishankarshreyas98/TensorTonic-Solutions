# Vector Subtraction

Vector subtraction measures the **signed difference** between corresponding elements of two vectors. In a prediction model, subtracting the actual values from the predictions tells us both the size and the direction of each error.

## Why the order matters

Let $A$ contain three predicted values and $B$ contain the actual values.

$$
A = [8, 3, 5]
$$

$$
B = [6, 7, 5]
$$

Subtracting $B$ from $A$ gives

$$
A - B = [2, -4, 0]
$$

The first prediction was 2 units too high, the second was 4 units too low, and the third was correct. Taking the absolute difference would lose the distinction between predicting too high and predicting too low.

In vector addition, exchanging the two inputs leaves the result unchanged. In subtraction, exchanging them reverses the sign of each nonzero difference.

## How values are stored

Each element in this exercise is a **32-bit floating-point number** that occupies four bytes. The same format can represent positive numbers, negative numbers and fractions. For example, subtracting 2.5 from 1.25 gives $-1.25$.

Some decimal fractions, such as 0.1, have no exact representation in binary floating point. For example, subtracting 0.2 from 0.3 in 32-bit floating point gives approximately 0.10000001. The small discrepancy comes from rounding the inputs to values the format can store.

## How neighboring threads read memory

The elements of each vector are stored next to one another in GPU memory. If the first element starts at byte offset 0, the next three start at offsets 4, 8 and 12.

The GPU executes threads in groups of 32 called **warps**. When neighboring threads in a warp read consecutive elements of the same vector, the GPU can combine their requests into a small number of memory transactions. This is called **memory coalescing**.

## Why threads can work independently

The difference at position 2 depends only on the two input values at position 2. It can be computed before or after the difference at position 0 without affecting either result.

Each thread writes to a separate output position, and the input vectors remain unchanged. No thread needs to wait for another thread’s result before computing its own.