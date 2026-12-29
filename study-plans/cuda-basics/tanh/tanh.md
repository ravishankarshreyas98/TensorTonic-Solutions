# Tanh

The hyperbolic tangent, usually called **tanh**, compresses a signed value into the interval between negative one and one. A positive value stays positive, a negative value stays negative and zero remains zero. A single GPU thread can apply the function to one input without knowing the scale or sign of any other entry in the vector.

The formula contains two exponentials. For inputs near zero they are close together, and for large inputs one can exceed the entire range of a float32 number. The output stays bounded in both situations. Understanding why it stays bounded gives you a way to reason about the calculation even where a direct evaluation fails.

## A difference measured relative to a total

Take two positive weights, one equal to $e^x$ and the other to $e^{-x}$. The first grows as the input increases while the second shrinks. At zero they are both one. A useful way to describe their balance is to compare their difference with their combined weight.

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

The numerator measures which weight is larger and by how much. The denominator measures the total amount available. Dividing by that total gives a signed fraction that tells you how strongly the balance favors one side.

For example, two weights of four and one have a difference of three and a total of five. Their balance is three fifths, or 0.6. Exchanging the two weights gives negative three fifths. Doubling both weights gives a difference of six and a total of ten, leaving the balance at 0.6.

This interpretation immediately explains the bounds. For two positive weights the size of their difference is always smaller than their sum. Even if one outweighs the other by a factor of a million, the smaller weight still contributes something to the total and takes something away from the size of the difference.

## A value you can calculate exactly

The natural logarithm of two is the input whose exponential equals two. Its value is about 0.6931. At this input the opposite exponential equals one half because reversing the sign of an exponent takes the reciprocal.

The numerator is therefore two minus one half, or 1.5. The denominator is two plus one half, or 2.5. Their ratio is 0.6, just as in the example with weights four and one. Both pairs have the same ratio between their weights.

| Input | Two weights | Balance |
| --- | --- | --- |
| $-\ln 3$ | $1/3$ and 3 | $-0.8$ |
| $-\ln 2$ | $1/2$ and 2 | $-0.6$ |
| 0 | 1 and 1 | 0 |
| $\ln 2$ | 2 and $1/2$ | 0.6 |
| $\ln 3$ | 3 and $1/3$ | 0.8 |

For the last row the difference is eight thirds and the sum is ten thirds. The common factor of one third disappears when you divide, leaving eight tenths. These convenient values let you check the shape of the function without needing many decimal places.

The logarithms in the table are exact mathematical inputs. A float32 buffer contains rounded approximations to them. You should expect answers close to the stated balances, with small differences possible in the last digits.

## Why the curve passes through the origin

Changing the sign of $x$ exchanges the two weights. Their sum remains the same while their difference changes sign. The mathematical name for this property is **odd symmetry**.

$$
\tanh(-x) = -\tanh(x)
$$

The only value that can equal its own negative is zero, which agrees with the result for equal weights. On a graph the negative half of the curve matches the positive half after rotating the graph halfway around the origin.

This makes tanh useful when a model needs a bounded response with a meaningful direction. A positive contribution can push a quantity upward and a negative contribution can pull it downward. In a recurrent neural network, for example, a candidate update to a memory value can contain both signs while the size of each component stays bounded.

A zero centered response has a specific meaning here. Zero input produces zero output and opposite inputs cancel in pairs. An arbitrary collection of outputs can still have a positive average if most inputs are positive. There is no calculation of a batch mean anywhere in the definition.

## What happens close to zero

For a small positive input such as 0.01, the two exponentials are approximately 1.01005 and 0.99005. Their difference is close to 0.02 and their sum is close to two. Dividing gives about 0.01, very close to the original input.

The reason is that for small $x$ the first weight is approximately $1+x$ and the second approximately $1-x$. Subtracting them leaves about $2x$, while adding them leaves about two. The resulting ratio is approximately $x$.

Near the origin the curve therefore follows a line with slope one. A small signal can pass through with very little change. Farther away, the increasing imbalance between the two weights limits how much larger the output can get.

| Input | Approximate output | Size lost to compression |
| --- | --- | --- |
| 0.01 | 0.0099997 | 0.0000003 |
| 0.5 | 0.462117 | 0.037883 |
| 1.5 | 0.905148 | 0.594852 |
| 3.5 | 0.998178 | 2.501822 |

A rule that simply cuts off all inputs above one would give exactly one for 1.5. The actual curve has already started bending well below that point and continues approaching one gradually. Even 0.5 changes visibly under tanh.

## Why repeated compression matters

Apply tanh once to 1.5 and the result is about 0.905. Apply it again to that output and the result drops to about 0.719. Every positive finite input has a mathematical response slightly smaller than itself, so repeated applications keep reducing its size. Negative values move toward zero from the opposite direction.

This gives another way to distinguish tanh from a hard cutoff. A cutoff would leave the value unchanged once it was inside the interval. Tanh continues to shape values inside that interval, with a smaller effect as they approach zero. For very small values rounding can make that change invisible.

## How tanh relates to sigmoid

Sigmoid gives a positive weight a share of a total. Tanh measures the difference between two shares of a total. To see the connection, call the first share $p$. The other share must be $1-p$, so their signed difference is $2p-1$.

For the two weights in tanh the ratio of the first weight to the second is $e^{2x}$. This is the same ratio used by a sigmoid with score $2x$. Combining these observations gives

$$
\tanh(x) = 2\sigma(2x) - 1
$$

The factor of two inside the sigmoid comes from the two exponents moving in opposite directions. The factor outside turns a share into a difference of shares. The subtraction moves the midpoint from a half to zero.

This relationship is useful for understanding why the curves look similar while having different scales. At $x = \ln 2$ the first share is four fifths and the other is one fifth, giving a difference of three fifths. Using the original score inside sigmoid would give a first share of two thirds and a difference of only one third.

The identity holds in exact arithmetic. In finite precision, subtracting one from a number extremely close to one can remove much of the information about a tiny input. A mathematically sound comparison between functions still deserves a separate numerical check.

## Why a direct ratio can fail at 100

Consider the input 100, which is within the scope of this exercise. The positive exponential is about $2.69 \times 10^{43}$, yet float32 can store finite values only up to roughly $3.4 \times 10^{38}$. Trying to represent that exponential in float32 produces an overflow.

The numerator and denominator both contain the same oversized quantity. Once both have become positive infinity the quotient is undefined and can appear as NaN. That result tells you something went wrong with the intermediate calculation. The original mathematical function has a clear limiting behavior.

For an input of $-100$, the second exponential is the oversized one. The numerator tends toward a large negative value while the denominator remains positive. A direct calculation can again encounter an undefined quotient, this time with opposite signs in the two parts.

Go back to the pair of weights four and one. Their balance was unchanged when both were doubled. The same reasoning allows both weights to be expressed relative to the larger one. A dominant weight can be described as one unit and the other as a very small fraction of that unit.

This observation explains why a stable evaluation is possible. The balance depends on the ratio of the weights, so their enormous absolute scale contains no useful extra information. A numerical method for tanh can exploit this freedom while also preserving detail close to the origin.

## Where tiny inputs lose their sign and size

At the other extreme, an input of $10^{-8}$ is a small but representable float32 value. Its true hyperbolic tangent is extremely close to the input. The two exponentials, however, are both so close to one that rounding them individually to float32 can produce one for each.

Subtracting those rounded weights produces zero. Their exact difference was around twice the input, but the two stored numbers no longer contain that distinction. This effect is often called **cancellation**, because subtracting nearly equal quantities removes the leading digits they share and can reveal the size of earlier rounding errors.

The large input problem and the small input problem therefore have different causes.

- **Near the tails**, a weight can grow beyond the representable range even though the desired ratio stays bounded.
- **Near the origin**, both weights are easy to store approximately, yet their small difference can carry most of the useful information.
- **At moderate inputs**, the weights are far enough apart to distinguish and small enough to represent, making this region convenient for hand checks.

A method that succeeds only at moderate inputs can give a convincing graph over a short interval. Looking at both ends and the center separately gives a better picture of how it behaves.

## Tracing independent scores on the device

The starter arranges 256 threads in each block. Consider a vector of 260 values with its last four entries equal to 100, $-100$, 0.5 and $-0.5$. These entries belong to the first four local positions of the second block.

The two extreme inputs should give results that round to one and negative one. The next two should give about 0.462117 and $-0.462117$. A failure on the first pair together with accurate results on the second suggests a problem with the range of an intermediate quantity.

A repeated copy of the first four results of the entire vector would suggest a different cause. The local positions in the second block repeat those in the first block. A thread needs its place in the whole vector to reach the correct score and output location.

All other threads of that final block lie beyond the supplied buffers. They have no valid score to evaluate. A complete thread assignment keeps these unused positions separate from valid positions that happen to contain a zero.

The device can combine nearby requests from neighboring threads because the float32 values are consecutive in memory. Each result calls for one input read and one output write. Evaluating a smooth function involves more arithmetic than a simple comparison, but none of those intermediate quantities need to be passed to a neighboring thread.

## Reading the result as a signed response

Three independent observations make useful checks on a vector of tanh results. The first concerns sign, the second concerns the amount of compression and the third concerns the effect of changing one input.

A negative input of moderate size should produce a negative output. A positive input of the same size should give the opposite value. The pair alone cannot establish that the function has the right scale because many other functions share that symmetry.

The logarithm examples supply a scale check, while a value such as 0.01 checks that small signals survive. At large magnitudes a finite endpoint is plausible in float32. An undefined output for a finite input indicates a failure even when all neighboring entries look correct.

Finally, changing one input from 0.5 to 100 should leave every other result untouched. The strongest score in a vector has no special status in this activation. Each position carries its own pair of mathematical weights and its own balance.

## Common mistakes to avoid

- **Clipping at one.** A moderate input such as 1.5 still has a smooth response below one.
- **Losing the negative sign.** Swapping the weights should reverse the balance for an opposite input.
- **Evaluating huge exponentials directly.** An input of magnitude 100 can produce an undefined quotient in float32.
- **Ignoring cancellation near zero.** Two rounded weights can become identical while their true difference still matters.
- **Confusing symmetry with centering a batch.** Each response depends only on its own input, regardless of the average score.