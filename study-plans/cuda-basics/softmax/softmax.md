# Softmax

Softmax converts a vector of scores into probabilities that share one total. Raising a single score can lower every other probability, even when all the other scores stay fixed. That dependence changes how to think about parallel work on the GPU.

Earlier activations let a thread finish an answer using just its own score. Here a thread can still own a single output position, but its score alone cannot tell it what fraction of the total belongs there. The central challenge is to obtain information about the whole vector and keep that information numerically meaningful across a wide range of scores.

## How scores become competing weights

A model choosing one label for an image might assign scores to a bird, a plane and a kite. The scores can be positive or negative and need no particular total. Softmax gives each label a positive weight by taking the exponential of its score, then gives it the corresponding share of all the weights.

For a vector of length $N$ the probability at position $i$ is

$$
y_i = \frac{e^{x_i}}{\sum_{j=0}^{N-1} e^{x_j}}
$$

The two indices have different jobs. The index $i$ identifies the label whose probability you want. The index $j$ visits every label in the denominator, including the one selected by $i$. Every probability uses exactly the same denominator.

The exponential has two useful properties here. A finite real score gives a positive mathematical weight, even when the score itself is negative. A higher score also gives a higher weight. Dividing all weights by a common positive number preserves that ordering.

Because each weight appears once across the numerators, adding all the probabilities gives the total weight divided by itself. This is why the probabilities sum to one in exact arithmetic.

## A distribution you can check by hand

Choose scores whose exponentials are easy to recognize. The natural logarithm of a positive number is the score whose exponential gives that number back. For the three labels use scores of zero, the logarithm of two and the logarithm of five.

| Label | Score | Weight |
| --- | --- | --- |
| Bird | 0 | 1 |
| Plane | $\ln 2$ | 2 |
| Kite | $\ln 5$ | 5 |

The total weight is eight. The bird receives one eighth, the plane two eighths and the kite five eighths. In decimal form the probabilities are 0.125, 0.25 and 0.625. The order matches the original labels even though the largest value is last.

Now increase the bird score to the logarithm of three. Its weight becomes three and the total becomes ten. The new distribution is 0.3, 0.2 and 0.5. The plane and kite have both lost probability despite retaining their original scores.

The ratio between the kite and plane probabilities remains five to two. Their common denominator cancels when you compare them. This gives a useful second check beyond the total. A vector of equal probabilities would sum to one too, but it would lose the relative preference between these labels.

## Why adding a constant changes nothing

Add a constant $c$ to every score. Each weight now contains the same extra factor because the exponential of a sum is the product of the exponentials.

$$
e^{x_i+c} = e^c e^{x_i}
$$

The numerator gains a factor of $e^c$ and the entire denominator gains that same factor. It cancels from their ratio. Softmax therefore depends on differences between scores and is indifferent to a common shift in exact arithmetic.

Consider the previous weights of one, two and five. Increasing every score by the logarithm of ten multiplies every weight by ten. The weights become ten, twenty and fifty, with a total of eighty. Their shares are still one eighth, two eighths and five eighths.

Multiplying the scores by a constant is a different operation. Doubling the original scores squares the weights, giving one, four and twenty five. The largest label now receives twenty five thirtieths of the total. A change in scale can sharpen the preferences even when it preserves the winning label.

This distinction matters because a common shift offers a way to change the numerical range of the calculation without changing the intended distribution.

## Choosing a safe reference score

For scores around 1000, direct exponentials exceed the largest finite float32 value. Adding several infinite weights and dividing an infinite numerator by that total can produce an undefined result. For scores around negative 1000, direct weights can all round to zero, leaving a zero denominator.

The common shift property lets us describe every score relative to the largest one. Call that largest score $m$. The shifted weights are

$$
w_i = e^{x_i-m}
$$

Every exponent is now zero or negative. At least one weight is exactly one because at least one score equals the maximum. The other mathematical weights lie between zero and one. Their total must therefore lie between one and $N$.

Take scores of 1000, 999 and 997. Relative to the largest, the scores are zero, negative one and negative three. The same relative scores arise from $-1000$, $-1001$ and $-1003$.

| Relative score | Weight | Approximate share |
| --- | --- | --- |
| 0 | 1 | 0.705385 |
| $-1$ | 0.367879 | 0.259496 |
| $-3$ | 0.049787 | 0.035119 |

The sum of the weights is about 1.417666. The largest weight equals one, yet the largest probability is only about 0.705385. A weight still needs to be interpreted relative to its total.

## What a reduction contributes

A **reduction** combines a collection of values into one summary. Finding the largest score is one reduction. Finding the sum of compatible weights is another. Both are different from a map, which produces a separate answer for every input.

Take the six scores $(-7,-3,-8,-4,-2,-6)$. A pairwise comparison of neighboring scores gives three winners, $-3$, $-4$ and $-2$. Comparing those winners gives the overall maximum of $-2$. Every discarded score already lost to a value that remained in consideration.

This illustrates how a reduction can distribute work. Several comparisons at the same level can proceed independently. Later comparisons depend on earlier winners. A similar tree of additions can combine partial sums, with each original contribution counted exactly once.

Unused positions deserve particular attention in a reduction. Zero contributes nothing to a sum, but zero would win a maximum comparison against every score in the negative example. A value that leaves a reduction unchanged is called an **identity**. The appropriate identity depends on which operation combines the values.

A zero reference for very negative scores would also defeat the numerical protection we wanted. If the real maximum were $-1000$, treating zero as the winner could let every weight disappear through underflow.

## Why a block cannot claim its own probability total

The starter groups threads into blocks of 256. A vector of 300 scores therefore reaches into a second block with 44 valid positions. The block boundary is a consequence of the launch arrangement. The mathematical distribution has no boundary there.

Give all 300 positions the same score. Every label has equal weight, so each should receive one three hundredth. If the first block normalizes among its own entries it assigns one two hundred and fifty sixth to each. The second assigns one forty fourth to each.

| Group | Correct group total | Independently normalized total |
| --- | --- | --- |
| First 256 | $256/300$ | 1 |
| Last 44 | $44/300$ | 1 |
| Entire vector | 1 | 2 |

Every individual result in the broken version is positive and smaller than one. Within each block all answers agree. Only a check spanning the boundary exposes that the two groups have each spent the entire probability budget.

A second experiment makes the dependence even clearer. Increase just the final score while keeping the other 299 fixed. The very first probability must decrease. Any design in which the first block can never learn about that change is missing information required by the formula.

## Combining summaries measured on different scales

A partial sum has meaning only in relation to the reference used to create its weights. Consider two groups with scores $(4,4)$ and $(1,1)$. Relative to its own maximum each group has two weights of one and a local total of two.

Those equal totals hide a substantial difference. A score of four has a weight about twenty times larger than a score of one when both are measured on the same scale. Treating the groups as equally important would erase that difference.

Relative to the common maximum of four, the first group still contributes two. Each entry of the second contributes $e^{-3}$, so that group contributes about 0.099574. Its share of the entire distribution is only about 0.047426.

The missing information was the local reference. A group summary expressed relative to one maximum cannot be added directly to a summary expressed relative to another. The common shift property explains how those units relate. Moving every score in a group down by three relative to a new reference multiplies every weight in that group by the same factor $e^{-3}$.

## When is a summary ready to use

A thread computing an individual exponential can keep its value private. A thread combining several contributions needs a way to see values produced elsewhere. CUDA provides shared memory within a block, where cooperating threads can place partial results for their neighbors.

A **barrier** is a meeting point where participating threads wait until the required group has reached the same stage. Within a block this can prevent a thread from reading a partial result before its producer has finished writing it. A barrier intended for a whole block requires consistent participation, including from threads that may have no original score to contribute.

The scope matters. A block barrier cannot guarantee that a different block has completed its part. Blocks can run in a different order from their numerical labels, and some may begin only after others finish. A block with the highest label has no automatic right to assume all earlier contributions are complete.

There are several ways to organize cooperation. A block can cover more scores than its thread count by assigning multiple contributions to each thread. Separate kernel launches ordered in the same CUDA stream can also provide a boundary between completed work and work that consumes it. The exercise allows changes to the host launch while keeping the external interface fixed.

The useful design question is what evidence each output owner has that its denominator covers every score and is ready to read. Answering that question requires both a mathematical argument about coverage and a CUDA argument about visibility.

## Rounding and the final total

Float32 addition rounds intermediate results. Adding many tiny contributions one at a time to a large running sum can lose increments that would have survived if combined with one another first. Different ways of grouping the additions can therefore produce slightly different totals.

A balanced reduction can help by combining quantities at comparable stages of accumulation. Extremely small shifted weights may still round to zero. The largest shifted weight remains one, protecting the denominator even when distant competitors make no represented contribution.

A useful set of checks separates rounding from larger structural errors.

- **One score** should receive the entire probability regardless of whether the score is large, negative or zero.
- **Tied maxima** should receive equal shares, with smaller scores retaining whatever probability their relative weights justify.
- **Equal scores spanning several blocks** should produce the same probability everywhere, including the short final block.
- **A common shift** should leave the distribution nearly unchanged when the input representation preserves the score differences.

Changing a score by a small amount near a very large common offset can disappear when the inputs are rounded to float32. No normalization can reconstruct differences lost before the kernel receives them. For a clean shift test, use modest whole number gaps that survive in both input vectors.

## Common mistakes to avoid

- **Normalizing separate blocks.** Each block spends a full unit of probability and the overall total grows with the block count.
- **Using zero as a maximum candidate for missing scores.** An all negative vector can acquire a false reference and lose every weight.
- **Adding partial totals with different references.** Equal local totals can describe groups with dramatically different global importance.
- **Relying on a block barrier across the grid.** Other blocks may still have unfinished contributions.
- **Checking only the total.** A uniform distribution can sum to one while ignoring every difference between scores.