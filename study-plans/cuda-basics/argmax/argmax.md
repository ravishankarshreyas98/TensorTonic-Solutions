# Argmax

**Argmax** gives the position of the largest value in an array. In a classifier, each position corresponds to a class. The maximum tells us the highest score, while argmax tells us which class received it.

## Reading the result as an index

The first position has index zero. For a model that assigns one score to each of four classes, the order of the classes determines what each index means.

| Index | Class | Score |
| --- | --- | --- |
| 0 | Cat | 0.12 |
| 1 | Dog | 0.41 |
| 2 | Bird | 0.06 |
| 3 | Fish | 0.41 |

Dog and fish share the highest score. This problem resolves ties by choosing the **lowest index**, so the answer is $1$. The score $0.41$ alone cannot identify which class was selected.

## What a group needs to remember

A maximum reduction can discard the position of each value. Argmax needs that position even after many comparisons, because the final answer refers to the original array.

For the first two classes, the highest score belongs to the pair $(0.41,1)$. For the last two, it belongs to $(0.41,3)$. The scores establish that there is a tie, and the original indices settle it.

Once a group discards the earlier of two equal maxima, later comparisons cannot recover its position. The tie rule matters within a group as well as between groups.

## How a tie crosses a block boundary

The starter code uses blocks of 256 threads. Entries 255 and 256 sit next to each other in the array but belong to different blocks. Within their respective blocks, their positions are 255 and zero.

If both entries share the highest score, comparing those local positions would favor the second block. Comparing the original indices gives $255$, regardless of which block finishes first.