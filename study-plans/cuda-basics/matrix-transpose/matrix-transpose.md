# Matrix Transpose

A matrix transpose exchanges the roles of rows and columns. Each value survives unchanged, but its destination in memory can move a long way from its original offset. The GPU has one thread per output entry, so a correct assignment must connect each source to exactly one destination while accounting for two different row widths.

Transpose is a useful way to study memory access because the operation itself needs no arithmetic on the values. A kernel can move every value to the right place and still generate many separate memory requests. Understanding why begins with the distinction between a matrix coordinate and a location in a flat buffer.

## What changes when the axes exchange roles

For an input $A$ with $M$ rows and $N$ columns, the output $B$ has $N$ rows and $M$ columns. If row $i$ and column $j$ identify a value in the input, that value belongs to row $j$ and column $i$ in the output.

$$
B_{ji} = A_{ij}
$$

A useful interpretation is a table of measurements with one row per sensor and one column per time. The transpose organizes exactly the same data by time, with one row per time and one column per sensor. Neither the values nor the order of the sensors within a time slice changes.

Consider three sensors measured at four times. Each row below lists the readings from the earliest time to the latest.

| Sensor | Four readings |
| --- | --- |
| 0 | 8, 2, 7, 5 |
| 1 | 3, 9, 4, 6 |
| 2 | 1, 0, 12, 11 |

The first time slice contains the first value from each sensor, giving 8, 3 and 1. The last time slice contains 5, 6 and 11. The transposed table therefore has four rows with three entries each.

| Time | Three readings |
| --- | --- |
| 0 | 8, 3, 1 |
| 1 | 2, 9, 0 |
| 2 | 7, 4, 12 |
| 3 | 5, 6, 11 |

The value 12 began at input coordinate $(2,2)$ and ends at output coordinate $(2,2)$. Its coordinate pair happens to stay the same. Its location in a flat buffer still changes, which is one of the most useful surprises in a rectangular transpose.

## Why the two row widths matter

Both buffers use row major order. This means each full row is laid out consecutively before the next row begins. The input has four entries in each row, while the output has three. A move down one row therefore covers a different number of elements in the two buffers.

For the value 12, the input has two complete rows of four entries before the current row. There are another two entries before column two, giving offset ten. In the output there are two complete rows of three and another two entries, giving offset eight.

The general relationship follows from counting complete rows in each buffer separately.

$$
\text{input offset} = iN + j
$$

$$
\text{output offset} = jM + i
$$

The output row number comes from the input column. Its width comes from the number of input rows. These changes have different causes. One follows from the coordinate exchange, while the other follows from how the resulting rectangle is stored.

| Value | Input coordinate and offset | Output coordinate and offset |
| --- | --- | --- |
| 2 | $(0,1)$ at 1 | $(1,0)$ at 3 |
| 3 | $(1,0)$ at 4 | $(0,1)$ at 1 |
| 6 | $(1,3)$ at 7 | $(3,1)$ at 10 |
| 12 | $(2,2)$ at 10 | $(2,2)$ at 8 |

A square input hides the difference in widths because $M$ and $N$ agree. A correct result on a square matrix can therefore leave an important part of the addressing untested.

## Why reshaping alone gives a different table

The input buffer begins with the sequence 8, 2, 7, 5, 3, 9. If you merely reinterpret the same sequence as rows of length three, the first output row would become 8, 2, 7. Those are three times from the first sensor.

The desired first output row contains 8, 3, 1. These values occupy input offsets zero, four and eight. They come from three different sensors at a fixed time. The change in shape describes how large the answer should be, while the coordinate relationship describes which values belong together.

Some numerical libraries can represent a transposed view using metadata that changes how far to move along each axis. Such a view can share the original data. Here the destination is a separate preallocated row major buffer. A consumer expects its first three consecutive values to be the first complete time slice.

This difference explains why writing the same flat sequence to the new buffer would leave meaningful work undone. A consumer reading a row at a time would see groups of adjacent original readings instead of measurements at a common time.

## Connecting a thread to both rectangles

The supplied launch arranges 16 by 16 threads in each block. The horizontal grid extent covers the $N$ input columns, and the vertical extent covers the $M$ input rows. Each valid input location has exactly one corresponding output location.

A thread therefore has two ways to describe its job. It can identify the source reading using a sensor and a time, or it can identify the destination using the same time and sensor in the opposite order. These are two descriptions of the same piece of work.

For the reading six in the example, the input position is one row down and three columns across. The output position is three rows down and one column across. The output row numbered three exists even though the input has only rows zero through two.

This is a common source of confusion when checking bounds. A row index of three would be invalid against the input height. The same number is a valid input column and therefore a valid output row. A coordinate can be judged only relative to the rectangle and axis it belongs to.

## Following a partial patch across the diagonal

Consider an input with 18 rows and 35 columns. The launch covers three blocks across and two down. The input patch in the upper right contains rows zero through 15 and columns 32 through 34. Only three of its sixteen local columns are useful.

The transposed output has 35 rows and 18 columns. Those same readings now occupy rows 32 through 34 and columns zero through 15. The tall narrow patch has become a short wide patch near the bottom left.

| Input patch | Useful input shape | Corresponding output shape |
| --- | --- | --- |
| Upper right | 16 by 3 | 3 by 16 |
| Lower left | 2 by 16 | 16 by 2 |
| Lower right | 2 by 3 | 3 by 2 |

A thread at input position $(17,33)$ belongs to the lower right patch. Its source offset is $17 \times 35 + 33 = 628$. Its destination is $(33,17)$, at offset $33 \times 18 + 17 = 611$. Both lie inside buffers of 630 values.

A neighboring thread at input column 35 would have no source even if its row were valid. A neighboring thread at row 18 would be equally invalid. A partial patch can have unused positions along either direction, so belonging to a launched block alone tells you little about whether a value exists.

## Why every destination has one owner

A transpose can be reversed by exchanging the coordinates again. Any output position $(r,c)$ points back to the unique input position $(c,r)$. Because the output has $N$ rows and $M$ columns, this reversed position always fits the input.

This reverse relationship proves two useful facts. Every valid output has a source, and two distinct input positions cannot target the same output. If their exchanged coordinates were equal, exchanging them back would make the original positions equal too.

Separate input and output buffers let the threads act independently. A thread writing a result cannot destroy a source that another thread still needs. This would be a more complicated issue for a transpose performed in place, where writing one side of a pair too soon could erase the other side.

The fact that the buffers are separate also matters for entries on the diagonal. Even if their coordinates and offsets happen to agree, the result still has to appear in the destination. Skipping an entry because it stays on the diagonal would leave that destination untouched.

## What a group of neighboring threads sees

Follow sixteen neighboring threads in one local row of the supplied block. Their input row stays fixed while their columns advance by one. In row major storage the source values are consecutive, so the device can combine nearby requests efficiently.

Their destinations follow a different pattern. The destination column stays fixed while the destination row advances. With 18 columns in the output, each successive destination is 18 float32 values away, or 72 bytes farther along the buffer.

| Input positions | Input offsets | Output offsets |
| --- | --- | --- |
| $(0,0)$ through $(0,2)$ | 0, 1, 2 | 0, 18, 36 |
| $(1,0)$ through $(1,2)$ | 35, 36, 37 | 1, 19, 37 |
| $(2,0)$ through $(2,2)$ | 70, 71, 72 | 2, 20, 38 |

The first row of this table shows concentrated reads and spread out writes. Looking down a column of the table reveals the opposite opportunity. Values from consecutive input rows at the same column land side by side in the output.

A warp contains 32 threads. With sixteen positions across a block, each warp spans two local rows. Its input requests consist of two nearby runs, and its output requests can include neighboring pairs in many different rows. Describing the whole warp as a single contiguous row would miss how the starter actually groups work.

## Why tiles are useful in faster transposes

A **tile** is a rectangular piece of a matrix handled as a group. The patch example showed that a tile can be read in one orientation and written in another. This gives an opportunity for threads to exchange responsibility for values within the group.

Shared memory is a small workspace accessible to threads of the same block. If a group can rearrange its values there, the threads responsible for nearby output locations can receive values originally fetched by different neighbors. This makes it possible to pursue nearby global reads and nearby global writes in separate phases.

That flexibility has a cost. A thread reading a neighbor's staged value needs assurance that the value has already been written. A block barrier can provide that coordination, and partial tiles require careful treatment of which staged entries contain meaningful data. The layout inside shared memory can also influence how efficiently threads access it.

These concerns explain why a faster transpose can require more coordination even though the mathematical mapping itself has no dependencies between output entries. The cooperation serves the memory access pattern. The basic coordinate exchange remains sufficient to understand the required result.

## Counting useful movement

A float32 transpose reads one four byte value and writes one four byte value per entry. For an 18 by 35 rectangle the useful total is $630 \times 8 = 5040$ bytes. The operation preserves every value, so there are no floating point additions or multiplications required on the readings.

Actual memory traffic can exceed the useful amount. A scattered request can force the device to handle many separate memory regions to deliver a small number of useful values. This explains why two transposes with the same shape and correct answers can have different execution times.

A straightforward copy of the same number of values provides a helpful mental comparison. Its neighboring reads and writes can both follow consecutive addresses. A transpose asks for the same amount of useful data movement while changing which neighbors end up together.

## Checks that expose the wrong permutation

A matrix whose entries are all distinct lets you trace a misplaced result back to its source. The first row of the output should reproduce the first input column, and the final output row should reproduce the last input column. These two checks cover opposite edges of the rectangle.

Applying a transpose twice should restore both the original shape and the original sequence. This is useful evidence but leaves a loophole. Copying the flat sequence unchanged twice also restores the original sequence. Inspecting a specific intermediate row closes that loophole.

A single row becomes a single column with the same flat ordering. A symmetric square matrix also looks unchanged after transpose. Both are legitimate boundary cases, yet neither can establish that values really moved as required on an asymmetric rectangle.

## Common mistakes to avoid

- **Reusing the input row width.** The output contains one column per original row.
- **Changing only the shape.** The first output row must collect values from the first input column.
- **Checking output rows against input height.** A wide input can create valid output rows beyond the original height.
- **Skipping diagonal entries.** The separate destination needs every value, including entries with unchanged coordinates.
- **Assuming nearby reads imply nearby writes.** Consecutive input columns become different output rows.