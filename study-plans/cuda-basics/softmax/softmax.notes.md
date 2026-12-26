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
- Functions such as __float_as_int and __float_as_uint ,__double_as_longlong, __longlong_as_double .. helps reiterpret the bits as opposed to a datatype conversion..