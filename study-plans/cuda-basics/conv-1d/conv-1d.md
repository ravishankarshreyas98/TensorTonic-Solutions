# 1D Convolution

A **1D convolution** combines neighboring entries in a sequence to measure a local pattern. In an audio recording, the size of a single sample tells us little about how quickly the sound changed. Comparing neighboring samples reveals a sudden rise, and repeating that comparison along the recording locates each rise.

In a neural network, a short list of weights determines which pattern produces a strong response. The input is a sequence of samples. At each position a group of consecutive samples forms a **window**. Each sample in that window gets multiplied by its corresponding weight, and the sum of the products becomes one output. A large response can indicate that the local signal has a shape the weights favor.

The interesting part for CUDA is that neighboring calculations can read almost exactly the same samples and still proceed independently. To see why, start by following the weights through two windows.

## A filter that responds to a rise

Take a signal with six readings in order, $4, 4, 7, 9, 3, 8$. We want to compare the latest reading in a group of three with the average of the two earlier readings. A steady signal should produce zero, a rise should produce a positive number, and a drop should produce a negative number.

The weights $(-0.5, -0.5, 1)$ express that comparison. Each earlier reading contributes negative half its value. Adding the most recent reading then gives the difference we wanted. The short sequence of weights is called a **filter** or **kernel**.

| Window position | Sample | Contribution |
| --- | --- | --- |
| First | 4 | $-2$ |
| Second | 4 | $-2$ |
| Third | 7 | $7$ |

The total is $3$. Move one place to the right and the readings become $4, 7, 9$. The contributions are now $-2, -3.5, 9$, so the next response is $3.5$. Although the latest reading rose by just two from the previous sample, it stands three and a half above the average of its two predecessors.

Pay attention to the reading $7$. It contributed its full value to the first calculation and negative half its value to the second. Its position in the signal stayed fixed. Its position **within the window** changed, which changed the weight it met.

## What moves and what stays fixed

Two kinds of position appear in every product. The window has a starting position in the full signal, and a weight has a position measured from the beginning of the filter. Counting both from zero makes the relationship especially clear. At start $i$, the weight at distance $a$ meets the sample at position $i+a$.

Call the signal $x$, the weights $w$, and the number of weights $kN$. The response $y_i$ gathers all those products into a single number.

$$
y_i = \sum_{a=0}^{kN-1} x_{i+a}w_a
$$

The summation means that the starting position stays fixed while the distance runs through the filter. For three weights, there are three products regardless of how long the recording is. This is a dot product between the weights and a short part of the signal.

There are two uses of the word kernel here. In signal processing it names the weights. In CUDA it also names the computation that runs on the device. When a problem describes a kernel of length three, that length belongs to the weights. The number of GPU threads depends on how many responses the signal can produce.

## Why the order of the weights matters

The operation above is technically **cross-correlation**. Deep learning commonly uses the word convolution for this convention. In mathematical convolution the weights would face the other way when placed over the same left to right window.

For the first three readings, reversing the filter would give weights $(1, -0.5, -0.5)$. The resulting response would be $4-2-3.5=-1.5$. That measures how far the earliest sample sits above the average of the later two. Even the sign of the answer changed.

A moving average makes a poor test of this distinction. Three equal weights stay the same under reversal. So does a symmetric filter such as $(1, -2, 1)$. If your calculations agree on both of those filters, you still need an asymmetric example to establish which end of the window receives the first weight.

A particularly transparent test uses $(0, 1, 2)$. The leftmost sample makes no contribution, the middle contributes once, and the rightmost contributes twice. You can check the direction of the comparison without doing any fractional arithmetic.

## Counting complete windows

The signal contains $N$ samples. A window of length $kN$ occupies the starting position and the next $kN-1$ positions. Its final sample must be at most $N-1$, the last legal position in the signal.

$$
i + kN - 1 \le N - 1
$$

The latest possible start is therefore $N-kN$. Counting from zero through that start gives $N-kN+1$ responses. The extra one accounts for the window beginning at zero, including the case where the filter fills the entire signal.

Return to the six readings and the three weights. There are four complete windows, and the last one ends exactly at the final reading.

| Start | Readings | Response |
| --- | --- | --- |
| 0 | $4,4,7$ | $3$ |
| 1 | $4,7,9$ | $3.5$ |
| 2 | $7,9,3$ | $-5$ |
| 3 | $9,3,8$ | $2$ |

A start at position four would have only two samples available. Supplying an extra zero would change the question by introducing a reading outside the recording. The word **valid** means every weight must meet a real sample. **Stride one** means every consecutive start is considered.

The response at position three belongs to the window starting there, even though our interpretation compares the reading at position five with earlier readings. A meaningful time label for a response and its physical place in the output buffer can differ.

## Which outputs depend on a sample

Reading the table down a column of windows gives another way to understand overlap. The first reading appears once, the second appears twice, and the third appears three times. Near the right edge those counts fall again because there are fewer complete windows containing a late sample.

Change only the third reading from $7$ to $9$. The increase of two has a different effect depending on which weight is above that reading.

- The first response rises by two because the changed sample meets the final weight.
- The next two responses each fall by one because the changed sample meets one of the negative weights.
- The final response stays at two because its window begins beyond the changed sample.

The new responses are $5, 2.5, -6, 2$. This is a useful way to reason about local processing. Even in a recording with millions of samples, a change to one reading can affect at most three responses for this filter. A weight of zero could narrow the effect further.

You can also run the argument backwards. If the very last response changes when only the first reading changes in this six-sample example, some calculation must have used a sample outside its intended window or written into another result's location.

## Independent work on the GPU

The table of four windows can be read in any order. A thread working on the last response can finish before the first response exists. The sum for each window depends entirely on the original signal and the weights, which remain available to every thread.

This exercise gives one output to each active thread. Each thread holds its own running sum in a register, a small piece of storage private to that thread. After the first two products of the second window the running sum is $-5.5$. Another thread computing the third window may be holding $-8$ at the same stage. Neither partial result has a use outside its own window.

Writing one completed value per window keeps these intermediate sums private. It also makes the amount of output traffic easy to predict. A filter with seven weights takes seven products per answer, yet it still needs just one completed float written for that answer.

There is an important difference between sharing a reading and sharing a destination. Two threads reading the same sample both see the original value. If a thread replaced that sample with its response, another thread could see the replacement before using the original. Separate input and output buffers keep the mathematical independence intact.

## Where a block boundary falls

The specified block contains 256 threads. For a signal of length 260 and a filter of length four, there are 257 complete windows. One full block covers starts zero through 255. A second block has a single useful start at 256.

| Start | Samples covered | Location |
| --- | --- | --- |
| 255 | 255 through 258 | First block |
| 256 | 256 through 259 | Second block |
| 257 | Would reach 260 | Outside output |

The final window in the first block reads three samples also needed by the second block. Both blocks can read those samples directly from device memory. Dividing the responses into blocks places no artificial boundary inside the recording.

Notice that 257 is a legal position in the input signal. It still fails as a starting position for a four-sample window. Any thread beyond the final output has no complete dot product to compute. An extra read can already be invalid even when the eventual write would be suppressed.

## How neighboring threads read the signal

Focus on four consecutive starts, say 20 through 23. At the first weight their samples occupy positions 20 through 23. At the next weight the positions are 21 through 24. The individual windows overlap, but at any given weight the group is reading consecutive addresses.

A GPU executes threads in groups called warps. When nearby threads request nearby addresses together, the memory hardware can often serve those requests with fewer transactions. This property is called **coalescing**. The exact number of transactions also depends on alignment and which threads are active.

The weights have a different access pattern. At a given distance every thread in the group needs the very same coefficient. Repeated requests for a small filter can benefit from caching. The number of products alone therefore tells you little about how many bytes reach the device's external memory.

For a more concrete comparison, sixteen consecutive windows of length five use eighty sample contributions. Their combined span runs from the first start through the last start plus four, covering just twenty distinct samples. This gap explains why reuse matters in convolution. Counting distinct samples describes an opportunity for reuse, while counting contributions describes the work each result requires.

## What changes with filter length

A filter of length one leaves the output length unchanged. With weight $-2$, every reading simply changes sign and doubles in magnitude. No two windows share a sample in this case, so the calculation resembles a pointwise scale.

At the opposite extreme a filter as long as the recording produces one dot product. The prescribed mapping then has only one useful thread even though that thread may have considerable arithmetic to perform. The mapping is easy to understand across both extremes, but the amount of parallel work varies substantially.

For a fixed signal length, increasing the filter length has two opposing effects. Each answer takes more products and there are fewer answers. The total number of products across all windows is

$$
kN(N-kN+1).
$$

With ten samples, filters of lengths two and nine both require eighteen products. The first spreads them across nine answers while the second spreads them across two. Equal arithmetic counts can therefore describe quite different workloads on a GPU.

## Checks that expose different errors

A constant signal makes every valid window identical. If the constant is $c$, the response is $c$ times the sum of the weights. Our rise detector has weights summing to zero, so a steady reading of any magnitude produces zero throughout. This checks whether all three contributions are present.

A single nonzero sample gives more information about alignment. Place a one at position two of a six-sample signal filled otherwise with zeros. With weights $(2, 3, 5)$, the four outputs are $5, 3, 2, 0$. The sample meets the last weight first as the window approaches from the left. Seeing those values in descending order is consistent with keeping the filter fixed throughout.

For fractional inputs, a sum of many products may differ slightly from hand arithmetic because float32 rounds intermediate values. Start with small integers and exactly representable halves when checking which samples participate. A missing window or reversed response pattern is usually much easier to diagnose with those values.

## Common mistakes to avoid

- **Reversing an asymmetric filter.** The first coefficient belongs to the earliest sample in each window under the convention used here.
- **Dropping the last complete window.** A window ending precisely at the final sample has all the readings it needs.
- **Using the signal length as the number of answers.** A valid reading position can still be too late to start a full window.
- **Restarting the signal at a block boundary.** The recording remains continuous even when adjacent responses belong to different blocks.
- **Carrying a sum between windows.** A shared reading can receive a different weight in every window that contains it, so each response needs its own total.