- Thinking of blocks and grids in multiple dimensions in a bit challening.

- Do not try to make a 1D index out of the 2D index of threads, this gets complicated quickly..
- Treat the threads as 2 dimensional block of threads
- The &lt;&lt;&lt;griddim(x,y,z),blockdim(x,y,z)&gt;&gt;&gt; where x is incremented first so be careful about which threads are used for which array elements so that we have** coalescing **.. (typically use x for column followed by y for rows, followed by z for the third /slowest incrementing dimension if necessary)
- Make sure the order of dimensions are correct .. here M is the number of rows in the matrix and N is the column dimension.