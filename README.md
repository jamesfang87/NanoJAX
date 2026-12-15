# NanoJAX
NanoJAX is an autodiff (automatic differentiation) and neural network library for Python. 

# Introduction
The syntax of NanoJAX is very similar compared to JAX:

A differentiable function in NanoJAX is written as an ordinary function taking and returning a `nanojax.Tensor`. Take the cubic function $f(x) = x^3$ as a first example, implemented in Python as follows.

```python
def f(x):
    return x * x * x;

```

To get the derivative, we call `grad()` on `f` which returns a callable derivative. This derivative is computed through reverse-mode automatic differentiation.

```python
df = nanojax.grad(f);
g = df(3.0);
```

Here, it is important to note that the result of `grad(f)` is a new function `df` such that `df(x)` evaluates to $\frac{df}{dx}(x) = 3x^2$. 
When `f` accepts more than one argument, `grad(f)` differentiates with respect to the argument named by the parameter `argnum`, which can be an integer or a tuple of integers. By default, `argnum = 0`.

When using `grad()`, there are a couple of restrictions on the function which can be inputted. The function must produce a scalar output (that is, it cannot have a rank greater than 0). The dtype of the Tensors being inputted must be floating point numbers.

Like in JAX, `grad()` can also easily be nested to calculate higher order derivatives:
```python
ddf = grad(grad(f));
g = df(3.0);
```

# Technical Details

NanoJAX uses a fast C++ core wrapped around a familiar and convenient Python API. This results in NanoJAX being able to match or exceed the performance of PyTorch for certain benchmarks. In the following tables, we trained 6 common ML models (see Tab. 1) using the SGD optimizer and measured the median training/inference time.

### Model Setup

| Model | Params | LR | Batch |
| --- | ---: | ---: | ---: |
| MNIST MLP (784→128→10) | 101,770 | 0.1 | 128 |
| MNIST deep MLP (784→256→128→10) | 235,146 | 0.05 | 128 |
| MNIST CNN (2×Conv2D) | 32,618 | 0.1 | 128 |
| MNIST autoencoder (784→128→32→128→784) | 209,968 | 0.05 | 128 |
| Synthetic LayerNorm/GELU MLP (64→128→64→10) | 17,610 | 0.05 | 128 |
| Synthetic Transformer (MHA + FFN) | 2,292 | 0.02 | 64 |

### Training

| Model | Nano train s/ep | Torch train s/ep | Nano/Torch |
| --- | ---: | ---: | ---: |
| MNIST MLP (784→128→10) | **0.2392** | 0.3658 | **0.65x** |
| MNIST deep MLP (784→256→128→10) | **0.4388** | 0.4412 | **0.99x** |
| MNIST CNN (2×Conv2D) | **8.58** | 12.23 | **0.70x** |
| MNIST autoencoder (784→128→32→128→784) | 0.9882 | **0.5081** | 1.94x |
| Synthetic LayerNorm/GELU MLP (64→128→64→10) | **0.0568** | 0.0623 | **0.91x** |
| Synthetic Transformer (MHA + FFN) | 0.2572 | **0.2066** | 1.24x |

### Inference

| Model | Nano infer ms | Torch infer ms | Nano/Torch |
| --- | ---: | ---: | ---: |
| MNIST MLP (784→128→10) | **0.042** | 0.059 | **0.71x** |
| MNIST deep MLP (784→256→128→10) | **0.081** | 0.111 | **0.73x** |
| MNIST CNN (2×Conv2D) | **6.529** | 12.118 | **0.54x** |
| MNIST autoencoder (784→128→32→128→784) | **0.091** | 0.188 | **0.48x** |
| Synthetic LayerNorm/GELU MLP (64→128→64→10) | 0.288 | **0.154** | 1.87x |
| Synthetic Transformer (MHA + FFN) | 0.546 | **0.458** | 1.19x |

### Correctness / Metrics

| Model | Nano metric | Torch metric |
| --- | ---: | ---: |
| MNIST MLP (784→128→10) | 95.70% | 95.58% |
| MNIST deep MLP (784→256→128→10) | 95.15% | 94.82% |
| MNIST CNN (2×Conv2D) | 98.22% | 97.72% |
| MNIST autoencoder (784→128→32→128→784) | 0.0643 | 0.0645 |
| Synthetic LayerNorm/GELU MLP (64→128→64→10) | 59.77% | 58.45% |
| Synthetic Transformer (MHA + FFN) | 85.60% | 78.96% |

### Environment details

| Item | Value |
| --- | --- |
| CPU | Apple M2 Pro |
| OS / machine | macOS-27.0.1-arm64-arm-64bit-Mach-O (arm64) |
| Python | 3.14.7 |
| NanoJAX | 0.1.0 |
| NanoJAX BLAS | Apple Accelerate (CBLAS, ACCELERATE_NEW_LAPACK) |
| NumPy | 2.5.4 |
| NumPy BLAS | accelerate |
| JAX / jaxlib | 0.12.0.1 / 0.12.0.1 |
| PyTorch | 2.15.0 |
| nanobind | 3.1.0 |
| Meson / Ninja | 1.10.2 / 1.13.2 |
| Compiler | Apple clang version 21.0.0 (clang-2100.3.34.2) |
| Threads pinned | 4 |

# Notes
Everything else is implemented except for CUDA support; I forgot to bring my system with CUDA to college, so hardware acceleration with CUDA will likely have to wait until the next time I go home, since I do not have access to a system with CUDA installed. 
