- break down the softmax into 

- calculating the denominator
- calculating the max

- Why this is important is because of e^x for large values of x can overflow..** giving us unstable answers.. **
- hence we multiply nr and dr by the following where c is the max value of the input array

$$\exp(-c)$$
- This doesn't change the answer since it will cancel out, but will provide stability
- Then calculating the softmax denominator
- Then calculating softmax
- We need to use a special function for atomic adds for max calculation as **atomicMax** **is not supported for float datatypes**. This is true even for the newer architectures (hopper/blackwell) as well. So we need to use this kind of function which reinterprets the float bits as integer

```
__device__ __forceinline__ float atomicMaxFloatFast(float* address, float val) {
    int ret = !signbit(val)
        ? atomicMax((int*)address, __float_as_int(val))
        : atomicMin((unsigned int*)address, __float_as_uint(val));
    return __int_as_float(ret);
}
```



- We are basically reinterpreting the bytes in the given address as an integer --&gt;
- The reason this works is because a bigger floating point number because even in IEEE representation , it will be bigger.
- atomic min if we have negative number because we are looking for the smaller negative number of the two..

```
We need to check sign bit only for val and not address. There are 4 cases
*addr val
   + + --&gt; bigger number wins, doesn't matter if sign is considered or not 
   + - --&gt; Again interpreting as unsigned makes sense. Whatever you do the -ve number will always be bigger since it will have 1 in the beginning and we are interpreting as unsigned.
   - + --&gt; if interpreted as signed int i.e vanilla int. Then however large in abs value the negative number is , it will always be seen as a negative number, so atomicmax makes sense
   - - --&gt; abs smaller negative number should win. example -8, -5. fp representation is 0xc1000000 and 0xc0a00000 respectively. When both are interpreted as unsigned -8 will have a greater absolute value .. so atomic min makes sense 

//Remember that in ieee floating point representation is closer to signed magnitude when the bits are reinterpreted as an integer or you can atleast think of it in that way 
//interpretation of bits as a set of signed or unsigned doesn't change the bits itself, its just how you interpret it .
```



- Functions such as __float_as_int and __float_as_uint ,__double_as_longlong, __longlong_as_double .. helps reinterpret the bits as opposed to a datatype conversion..