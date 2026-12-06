import numpy as np

A = np.array([1, 2, 3])

print(A[0])     # 1 (first element, not A[1])
print(A[-1])    # 3 (last element)
print(A[:2])    # [1 2] (first two elements)