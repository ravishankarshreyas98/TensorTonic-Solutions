# Matrix Addition

Matrix addition combines values at matching positions in two matrices of the same shape. The arithmetic is the same as in vector addition. The new question is how a row and a column identify a value in GPU memory.

## Rows and columns

A matrix with $M$ rows and $N$ columns contains $M \times N$ elements. Adding two matrices preserves both dimensions.

$$
\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}
+
\begin{bmatrix}2&0&1\\3&1&2\end{bmatrix}
=
\begin{bmatrix}3&2&4\\7&6&8\end{bmatrix}
$$

Rows and columns are numbered from zero. At row 1, column 0, the first matrix contains 4 and the second contains 3. Their sum, 7, occupies that same position in the output.

## How a matrix fits in a flat buffer

In **row-major storage**, the values of the first row appear together, followed immediately by the values of the second row. The first matrix above occupies six consecutive positions.

| Buffer position | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Value | 1 | 2 | 3 | 4 | 5 | 6 |
| Row | 0 | 0 | 0 | 1 | 1 | 1 |
| Column | 0 | 1 | 2 | 0 | 1 | 2 |

Moving one column to the right advances one position. Moving one row down in the same column advances three positions because each row contains three values. This distance is called the **row stride**, measured here in elements.

## How a block covers a matrix

The starter code arranges threads in blocks that are 16 positions wide and 16 high. The horizontal direction follows columns, and the vertical direction follows rows.

A matrix with 18 rows and 20 columns needs two blocks in each direction. The bottom-right block overlaps only the last two rows and the last four columns. Just eight of its 256 threads correspond to valid entries.

A thread can be inside the valid row range while its column falls outside the matrix. Both coordinates matter, even when the underlying buffer is a single array.