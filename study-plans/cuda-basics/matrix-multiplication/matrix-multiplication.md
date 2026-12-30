# Matrix Multiplication

Matrix multiplication combines a row of one matrix with a column of another to produce a single number. Each output has its own row and column, so many outputs can be calculated in parallel. Within one output, however, several products must contribute to a common sum.

This combination of independent outputs and repeated input use is central to GPU work in neural networks. A single input feature can influence many outputs, and a single learned weight can apply to many examples. The challenge is keeping track of which values belong together as threads move through two matrices with different shapes.

## Why three dimensions appear

Take a batch of $M$ examples. Each example has $K$ measured features, so the input matrix $A$ has one row per example and one column per feature. A second matrix $B$ contains the weights for $N$ output scores. Its rows correspond to features and its columns to scores.

A single score for one example uses every feature of that example together with the corresponding weight for that score. This is why the number of columns in $A$ must match the number of rows in $B$. Both dimensions describe the same list of features.

| Matrix | Shape | Meaning of an entry |
| --- | --- | --- |
| $A$ | $M$ by $K$ | One feature of one example |
| $B$ | $K$ by $N$ | Weight of one feature for one score |
| $C$ | $M$ by $N$ | One score for one example |

The output keeps the example dimension from the first matrix and the score dimension from the second. The feature dimension disappears from the shape because all its contributions are combined into a single number at each output coordinate.

This interpretation also explains why the order of the matrices matters. Exchanging them can make the shared dimensions incompatible. Even when both orders are mathematically defined, they generally combine different sets of values and give different answers.

## What belongs to one output

For a fixed example $i$ and score $j$, the mathematical definition is

$$
C_{ij} = \sum_{k=0}^{K-1} A_{ik} B_{kj}
$$

The index $k$ identifies a feature. At each value of $k$, the feature from the selected example meets the weight for that same feature and selected score. Multiplying the pair gives one contribution. Adding the contributions gives the **dot product** of the row and column.

The indices have three different roles.

- **The row index** stays fixed because all feature values belong to the same example.
- **The column index** stays fixed because all weights belong to the same output score.
- **The feature index** changes because every feature contributes once to that score.

A matrix addition would use a single pair of entries at matching coordinates. Here one output can depend on a long row and a long column. Two matrices of different shapes can participate as long as their shared feature counts agree.

## A rectangular product by hand

Consider two examples with three features each and four scores to produce. The dimensions are $M=2$, $K=3$ and $N=4$. The input rows are deliberately different so you can distinguish a repeated row from a correct second result.

| Example | Feature values in $A$ |
| --- | --- |
| 0 | 2, $-1$, 3 |
| 1 | 0, 4, 1 |

Each row of the weight matrix lists how one feature contributes to the four scores. To read the weights for a particular score, follow the same position down all three rows.

| Feature | Weights in $B$ |
| --- | --- |
| 0 | 1, 2, 0, $-1$ |
| 1 | 3, 0, $-2$, 1 |
| 2 | 2, 1, 4, 2 |

Focus on the third score of the first example, at coordinate $(0,2)$. The selected row of $A$ contains 2, negative one and three. Column two of $B$ contains zero, negative two and four. The two lists have the same length because each has one entry per feature.

| Feature | Product | Running total |
| --- | --- | --- |
| 0 | $2 \times 0$ | 0 |
| 1 | $(-1) \times (-2)$ | 2 |
| 2 | $3 \times 4$ | 14 |

The final answer at this coordinate is fourteen. The first contribution vanishes because its weight is zero. The second is positive because both factors are negative. The third adds twelve, so a calculation that kept only the last product would fall short by two.

## Reusing the row and the column

Move one position to the right in the output. The example stays the same, but the new weights are negative one, one and two. The contributions are negative two, negative one and six, giving three.

Moving down from the original position changes the example while retaining the weights zero, negative two and four. The second example has features zero, four and one. Its contributions are zero, negative eight and four, giving negative four.

The completed result has eight entries.

| Example | Four output scores |
| --- | --- |
| 0 | 5, 7, 14, 3 |
| 1 | 14, 1, $-4$, 6 |

The first score of the second example is fourteen because $0 \times 1 + 4 \times 3 + 1 \times 2 = 14$. The same output value occurred in the first example at a different column, with completely different contributions. Equal answers alone tell you little about whether the correct row and column met.

## How the three buffers are laid out

All three matrices use row major storage, so each row occupies consecutive positions. The row width in $A$ is $K$, the number of features. The row width in $B$ is $N$, the number of scores. The output also has width $N$.

For the worked example, row zero of $A$ occupies offsets zero through two and row one occupies offsets three through five. In $B$, the first row occupies offsets zero through three, the second four through seven and the third eight through eleven.

The selected score at $(0,2)$ therefore uses the following positions in the input buffers.

| Feature | Offset in $A$ | Offset in $B$ |
| --- | --- | --- |
| 0 | 0 | 2 |
| 1 | 1 | 6 |
| 2 | 2 | 10 |

One sequence advances by one because it follows a row. The other advances by four because it follows a column through rows of width four. The column has three entries, but the spacing between them is four. Length and spacing describe different properties.

For arbitrary shapes the three offsets follow from counting complete rows and then the position inside the current row.

$$
\text{offset in A} = iK + k
$$

$$
\text{offset in B} = kN + j
$$

$$
\text{offset in C} = iN + j
$$

When all dimensions are equal, using the wrong width may happen to give the right number. Keeping the dimensions distinct in a hand example makes the storage rules easier to verify.

## How the launch relates to the result

The supplied grid covers the output rectangle with blocks of sixteen threads across and sixteen down. Each valid thread owns one output entry. Its horizontal position selects a score, and its vertical position selects an example.

There is no third grid direction for the features in this assignment. A thread responsible for one score has responsibility for every contribution to that score. Increasing the feature count increases the amount of work per output while leaving the number of outputs unchanged.

Take a product with 17 examples, 19 scores and five features. The output contains 323 entries. The launch covers two blocks across and two down, leaving only one row and three columns of useful work in the lower right block.

The three useful threads there own coordinates $(16,16)$, $(16,17)$ and $(16,18)$. Each has five products to account for. The thread at column 19 has no score to produce, even though the selected example exists. A thread at row 17 has no example, regardless of the column.

The count of valid outputs and the length of their dot products are independent. A one by one output can still require a thousand products. A large output can have just one product per coordinate when the shared dimension is one.

## Why a private running total works

A dot product reduces multiple products to a single number. In softmax several output owners needed the same summary of the whole vector. Here each summary belongs to just one output. The thread that owns that output can keep its partial total privately.

Before any contributions have been included, the sum of the empty collection is zero. After two contributions the partial total should contain exactly those two products. This gives a useful way to inspect a calculation that produces a suspicious answer.

In the earlier trace, a total of twelve at the end is consistent with retaining only the final product. A total of two is consistent with stopping before the final feature. A total of sixteen could arise from counting the second contribution twice. Each possibility suggests a different place to examine in the list of contributions.

The previous contents of the output buffer have no role in this total. The task supplies space for the finished matrix and does not specify an existing matrix to add to the product. A private sum also avoids competition between several threads trying to update the same destination.

## What neighboring threads read together

Consider sixteen threads in one local row of a block. They own different columns of the same output row. At a fixed feature they all need the same feature value from $A$, while their weights from $B$ occupy sixteen consecutive positions in one row.

This is an important change of perspective. One thread following a column through time reads weights separated by the row width. Many neighboring threads at the same feature read adjacent weights. Both descriptions are true because they compare different sets of accesses.

CUDA handles groups of 32 threads called warps. In this block shape a warp spans two local rows. At a fixed feature the two rows need two feature values from $A$ and the same set of weight columns from $B$, assuming a full patch. Nearby requests and repeated addresses can reduce the traffic needed to supply the group.

This explains why seeing a large stride in one thread's sequence is only part of a memory analysis. The hardware can combine requests issued together by neighboring lanes. It also has caches that can serve data already requested by other work.

## The opportunity for reuse

A full 16 by 16 patch contains 256 output entries. At a single feature those entries require 256 multiplications. Yet the patch needs only sixteen distinct feature values from $A$ and sixteen distinct weights from $B$ for that feature.

Each feature value participates in sixteen different columns of the patch. Each weight participates in sixteen different rows. A tiled matrix multiplication can make this reuse explicit by letting a block cooperate on bringing groups of values into shared memory.

Such cooperation introduces additional responsibilities. Threads need to know when the shared values are ready and when it is safe to replace them with another group. The present one owner per output calculation can be understood without those mechanisms. The repeated demand for the same inputs explains why more advanced kernels invest in them.

The mathematical work grows with all three dimensions. There are $MN$ output entries and $K$ products per entry, giving $MNK$ multiplications. Counting input uses this way describes the requested arithmetic. It cannot tell you exactly how many bytes reach the memory chips because reuse depends on how the computation is organized.

## Rounding and diagnostic products

Float32 accumulation can introduce small differences when products have very different magnitudes or cancel each other. GPU arithmetic may combine a multiplication and an addition with one rounding through a fused operation. A hand calculation that rounds the product separately can differ in its last digits.

Small integer examples help isolate coordinate errors before considering numerical precision. A particularly revealing weight column contains one at a single feature and zeros elsewhere. The corresponding output column must reproduce that feature from every example.

Two such columns selecting different features test whether the output column really changes the chosen weights. A third column with a negative weight checks the sign. Choosing the last feature for one of the columns also exposes a calculation that omits the final contribution.

## Common mistakes to avoid

- **Using the output width as the dot product length.** Each score needs one contribution per feature.
- **Reading a row of weights.** A fixed output score draws its weights from one column of the second matrix.
- **Using one row width everywhere.** The feature matrix and weight matrix can have different strides.
- **Discarding earlier products.** A final contribution of twelve can belong to a total of fourteen.
- **Including the old destination value.** The supplied output provides storage for the product alone.
- **Assuming a column walk prevents nearby reads.** Neighboring threads can request consecutive weights at the same feature.