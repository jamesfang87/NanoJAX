from nanojax import grad
from nanojax import ones


# f(x) = x^2
def f(x):
    return x * x


df = grad(f)  # f'(x)
ddf = grad(grad(f))  # f''(x)

x1 = ones([])  # Scalar tensor holding 1.0

print(df(x1))  # f'(x) = 2x; f'(1) = 2
print(ddf(x1))  # f''(x) = 2; f'(1) = 2
