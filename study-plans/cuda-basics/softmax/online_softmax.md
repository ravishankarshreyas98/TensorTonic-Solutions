Online softmax notes

- Vanilla softmax looks like this --> we calculate max, then denominator, then the final softmax
<img width="447" height="487" alt="image" src="https://github.com/user-attachments/assets/a611395a-0d73-4c74-ab5a-bac80c591631" />

- This picture summarizes online softmax. More details in this paper **https://arxiv.org/pdf/1805.02867**
<img width="1120" height="492" alt="image" src="https://github.com/user-attachments/assets/aa80a73a-5da6-4321-be9f-60739a5e32bc" />

- Basically what we are doing is imagine until an element j-1 we have calculated some maximum, after seeing element xj we realize its not the maximum, then we are essentially making a fix. The fix being , the previous max we have calculated is wrong, so remove that factor e<sup>-m<sub>j-1</sub></sup>  and multiply the new max factor e<sup>-m<sub>j</sub></sup> .. in addition to this we need to add the current exponent term for xj which is e<sup>x<sub>j</sub>-m<sub>j</sub></sup>.

- Note that the scaling factor for the denominator is always between zero and 1 since e<sup>m<sub>j-1</sub>-m<sub>j</sub></sup> will be between 0 adn 1. Since m is running max, the new max (m<sub>j</sub>) is always bigger than the old running max  (m<sub>j-1</sub>)

- Generalizing , we basically need to calculate running max and running denominator , so we define this operator.. 
<img width="1504" height="346" alt="image" src="https://github.com/user-attachments/assets/5b03febe-4a42-4123-8f99-f558bb3e9686" />
  - So if for each element we have [m<sub>k</sub>>,d<sub>k</sub>] = [x<sub>k</sub>,1] . This is because for a single element max = x<sub>k</sub>.. so e<sup>x-m</sup> = e<sup>0</sup> = 1.
  - Now when we do the operator on 2 elements is defined as taking max between them for max calculation, and denominator is sum of the terms mentioned (similar to the intuition presented before.. fix the previous max if required by adding a scaling factor to the d<sub>i</sub>.. which gives us 
  [max(m<sub>i</sub>,m<sub>j</sub>) , d<sub>i</sub>x e<sup>m<sub>i</sub> - max(m<sub>i</sub>,m<sub>j</sub>)</sup> + d<sub>j</sub>x e<sup>m<sub>j</sub> - max(m<sub>i</sub>,m<sub>j</sub>)</sup>

  - The seond term might be **fishy** .. to clarify.. the i and j here represent **disjoint** **subsets** of elements (imagine the denominator as partial sums of disjoint group of elements being added together, and what is shown in the figure is 2 such disjoint sets being brought together)

- This in addition to the fact that the **operator** below is associative, commutative, and has an indentity element i.e [ -inf, 0] makes online softmax possible on GPUs since the order of threads finishing is non-deterministic across all the threads running on a GPU (blocks need not run concurrently, warps take different amounts of time etc)
