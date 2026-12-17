# Matrix Transpose

Transposing a matrix turns each row into a column. In a table with one row per sample and one column per feature, the transpose puts all values of a single feature together in one row.

## What changes when the axes swap

The matrix $A$ below has two rows and three columns. Its transpose, written $A^{\mathsf T}$, has three rows and two columns.

$$
A=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}
$$

$$
A^{\mathsf T}=\begin{bmatrix}1&4\\2&5\\3&6\end{bmatrix}
$$

The value 5 starts at row 1, column 1 and stays there. The value 3 moves from row 0, column 2 to row 2, column 0. In both cases, exchanging the coordinates determines the destination.

## Why the row width matters

Both matrices use **row-major storage**. Reading each matrix one row at a time gives the following buffers.

| Position | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Input | 1 | 2 | 3 | 4 | 5 | 6 |
| Output | 1 | 4 | 2 | 5 | 3 | 6 |

The value 5 kept its row and column, yet its buffer position changed from 4 to 3. The input has three elements per row and the output has two. A square matrix can hide a mistake in the row width because both widths happen to be equal.

## How a transpose affects memory access

The first three input values occupy consecutive positions. Their destinations are positions 0, 2 and 4. This regular gap between addresses is called a **stride**.

The starter code uses a block of $16 \times 16$ threads. CUDA numbers threads across the horizontal direction first, so a warp of 32 threads spans two groups of 16. With one thread per input position, each group covers part of a different input row.

In a full block, neighboring threads within each group read consecutive values. Those values become a column in the output, so the writes are spaced one output row apart. The GPU may need more memory transactions for these writes than for the reads, even though both move the same number of values.