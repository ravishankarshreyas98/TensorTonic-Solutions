# Histogram

A classifier has produced a batch of predictions. To see whether it favors one class, we can count how many times each class appears. A **histogram** stores those counts in an array, with one entry called a **bin** for each possible class.

The arithmetic is simple because every prediction adds one to a counter. The parallel difficulty comes from the destination of that addition. Neighboring GPU threads can read different predictions at the same time and discover that they both need to change the very same counter.

This exercise uses integers that already identify the bins. A prediction of three goes into bin three, regardless of where it occurs in the input. That distinction between the position of a prediction and the value stored there explains most of the interesting behavior of a GPU histogram.

## From observations to counts

With four classes numbered zero through three, consider the predictions $[3,1,3,3,1]$. There are five observations and four possible categories. The output has four positions, including a position for each category that never appeared.

| Bin | Input positions contributing | Count |
| --- | --- | --- |
| 0 | None | 0 |
| 1 | 1 and 4 | 2 |
| 2 | None | 0 |
| 3 | 0, 2 and 3 | 3 |

The final histogram is $[0,2,0,3]$. The first entry describes class zero even though the first prediction was three. The last entry describes class three even though the final prediction was one.

Counting from zero applies to the class labels and array positions. A count itself begins at zero and increases by one for every occurrence. The class labeled zero is an ordinary category, so a zero in the input contributes just as much to the total count as any other value.

Rearranging the predictions into $[1,1,3,3,3]$ gives exactly the same histogram. The original order is lost once the counts are complete. This makes a histogram useful for measuring frequency but insufficient for recovering when the model made each prediction.

## Two ways to describe the same count

Let $N$ denote the number of observations and $B$ the number of bins. Each input $x_i$ is a valid label between zero and $B-1$. For any chosen bin $b$, a simple mathematical description counts one for a match and zero for everything else.

$$
h_b=\sum_{i=0}^{N-1}\mathbf{1}\{x_i=b\}
$$

The expression inside the sum is an **indicator**. It equals one when the condition inside the braces holds. For bin one in the example, the indicators are $[0,1,0,0,1]$, which sum to two.

This viewpoint treats each bin as a separate reduction over the entire array. It makes the definition clear, but independently examining every prediction for each bin would repeat a great deal of work. With 256 bins, a single observation could be inspected 256 times.

The other viewpoint follows a prediction directly to its destination. Each observation already supplies the label of the one bin that should receive its contribution. This avoids searching through unrelated classes and changes the challenge from finding matches to coordinating updates.

## What the total can tell us

Every prediction belongs to exactly one category, so adding the completed counts must recover the number of observations.

$$
\sum_{b=0}^{B-1}h_b=N
$$

In the five-prediction example, the counts add to five. A sum of four would reveal a missing contribution, and a sum of six would indicate that something had been counted twice or an extra contribution had entered the result.

A correct total is useful evidence, but consider the alternative output $[0,3,0,2]$. It also sums to five. The counts of classes one and three have been exchanged, so the output describes a different batch.

A stronger check is to change just one prediction and predict the difference between histograms. Replace the value at position two with zero. Bin three loses one, bin zero gains one, and the other bins stay unchanged. The new histogram is $[1,2,0,2]$.

This change preserves the total while identifying exactly which counters depend on the modified observation. If changing a single label affects three bins, the result cannot describe the requested frequency counts.

## How two increments can become one

Consider a counter that currently contains seven. Two threads have read different predictions with the same class label. Each needs to raise that counter by one, so the correct final value is nine.

An ordinary increment involves reading the current count, adding one and writing the new value. The following sequence is possible when those actions are allowed to overlap.

| Moment | First thread | Second thread |
| --- | --- | --- |
| First | Reads 7 | Reads 7 |
| Next | Computes 8 | Computes 8 |
| Last | Writes 8 | Writes 8 |

Both threads did the arithmetic correctly. Both wrote the result they calculated. Yet the counter gained only one, because the second write carried no information about the first contribution. This is a **lost update**.

If one thread happened to finish its write before the other read the counter, the final value could instead be nine. A result that depends on the timing of conflicting operations is a race. One successful run on a small input offers little confidence that ordinary updates will count correctly under different scheduling.

The conflict concerns a particular memory location. Threads working on bins one and three can change their separate counters without overwriting one another. Two predictions widely separated in the input can still conflict if their labels direct both updates to bin three.

## What an atomic update guarantees

An **atomic increment** makes the change indivisible with respect to competing atomic updates to the same counter. The two contributions to seven take effect in some order. One raises the count to eight and the other raises it to nine.

Which thread contributes first is unimportant here. Every contribution has the same size, and integer addition yields the same total in either order within the permitted count range. The histogram asks for the final frequency of a class, so it has no need to record which observation arrived first.

Atomicity has a limited scope. It protects the update to the selected counter. It gives no promise that other counters have finished changing or that a thread reading the whole histogram midway through the work will see a completed distribution.

A block barrier addresses a different question. It can bring the threads of a block to a common stage, but those threads can still read the same old count after the barrier and overwrite one another. Threads from separate blocks can also reach the same global counter. The updates need protection wherever the conflict can occur.

## Where the initial zeros come from

The supplied launcher clears the output counts before counting begins. A bin that never receives an observation therefore remains zero. A bin receiving its first observation starts at zero and becomes one.

Clearing a counter again during the counting work can destroy valid contributions. A block assigned later input positions could begin early, add several counts to bin two and finish before another block attempts to initialize that bin. The later clear would erase every contribution already present there.

CUDA gives blocks positions in a grid, but those positions describe the work assigned to each block. They do not establish a global sequence in which one block always initializes data before the others start using it.

There is a separate initialization question if a block keeps its own temporary counters in shared memory. Those counters occupy different storage from the supplied output. The initial zeros in the global histogram say nothing about the contents of a temporary local histogram.

## Why equal input sizes can run differently

The starter groups 256 threads per block. With consecutive observations assigned to neighboring threads, the input reads are consecutive 32-bit integers. The GPU can often combine these nearby requests into efficient memory transactions.

The destinations of the updates depend on the data. The same 256 input positions could contain each label once, a handful of repeated labels or 256 copies of one label. The number of contributions is identical in all three cases.

| Pattern across 256 observations | Bins touched | Largest count |
| --- | --- | --- |
| Each label appears once | 256 | 1 |
| Four labels appear equally often | 4 | 64 |
| One label appears throughout | 1 | 256 |

When many threads try to change the same address, the competition is called **contention**. Updates to that address have to take effect in a way that preserves each contribution. Spreading the updates across different addresses gives the hardware more independent work.

The distribution across nearby observations matters too. Consider one batch containing 256 zeros followed by 256 ones and another batch alternating zero and one for 512 entries. Both give the histogram $[256,256]$. In the first batch each block targets only one counter. In the second each block contributes to both counters.

The final histogram alone cannot reconstruct the timing of those requests. The ordering of the input can influence performance even though it has no effect on the mathematical answer.

## Combining counts from separate groups

A useful property of histograms is that the histogram of two groups together equals the sum of their corresponding counts. Split eight observations into $[1,2,1,1]$ and $[2,0,1,2]$, using three bins.

| Group | Observations | Local counts |
| --- | --- | --- |
| First | $[1,2,1,1]$ | $[0,3,1]$ |
| Second | $[2,0,1,2]$ | $[1,1,2]$ |
| Combined | Eight observations | $[1,4,3]$ |

The first group contributes three to bin one in a single summary, and the second contributes one. Their combined count is four. The three matching observations in the first group no longer need separate updates to a shared global counter once their local total is available.

A block can use shared memory to hold one such local histogram. With at most 256 signed 32-bit counts, the storage for a complete set of local counters is at most 1024 bytes per block. Each block has its own copy, so an update to one block's local bin cannot overwrite another block's local bin.

Threads within the same block can still collide on the same local counter. The local counts also need to be complete before they are merged, and several blocks can contribute totals to the same global destination. Grouping the work reduces some conflicts while leaving others to coordinate.

## When local counts are worth the work

For 256 copies of one label, a local summary has just one nonzero count. That single total can represent all 256 observations when contributing to the global histogram. With 256 distinct labels, the summary still has 256 nonzero counts, each equal to one.

A local histogram also requires time to clear its counters, coordinate the threads and inspect the results for merging. These costs can dominate for a short input or a group with little repetition. A direct protected update per observation can be attractive when the distribution is already spread out.

The choice concerns where the additions occur. Every input still contributes exactly one to its selected bin, and every completed histogram must contain all $B$ counts. A faster approach that occasionally loses a repeated label changes the distribution being measured.

## Boundaries that make useful tests

With 257 observations, the first block covers 256 entries and only one thread in the second block has a real prediction to read. Give the first 256 entries label zero and the final entry label three. With four bins the answer must be $[256,0,0,1]$.

This test distinguishes a missing final observation from interference between updates to the popular bin. If bin three stays empty, the final input may have been missed. If bin three is correct but bin zero is too small, the repeated updates deserve attention.

Other small changes test different properties.

- With one bin, every permitted input equals zero and the only count must equal the input length.
- With one observation and 256 bins, exactly one count is one and all other counts remain zero.
- With the largest valid label repeated, the final bin receives every observation, checking the upper end of the label range.

Even the largest possible count is only 65,536, which fits in the signed 32-bit output. There is no rounding tolerance to consider. Each category should have its exact integer frequency on every run.

## Common mistakes to avoid

- **Counting positions instead of labels.** The value stored at a position chooses the bin that receives the contribution.
- **Losing simultaneous increments.** Separate reads and writes can overwrite another thread's work when observations share a label.
- **Clearing a live output counter.** The launcher already supplies zeros before any block starts counting.
- **Skipping repeated predictions.** Each occurrence contributes once, including consecutive copies of the same label.
- **Reading a nonexistent final entry.** Extra threads in the last block have no observation and must contribute nothing.