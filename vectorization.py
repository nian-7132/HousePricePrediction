import numpy as np
w=np.array([1,2,3])
b=4
x=np.array([10,20,30])
print(np.dot(w,x)+b)
x=x*0.75
print(x)
a = np.array([1,  2,  3], dtype = complex)
print (a)
a = np.array([[1, 2, 3, 4, 5],[1, 2, 3, 4, 5]] , ndmin =  8)
print (a)
print (a.shape)
b=np.array(object, dtype = None, copy = True, order = None, subok = False, ndmin = 0)
print (b)

a = np.zeros((2,5))  # 1行5列，元素全是0
print(a)

b = np.ones((1,5))   # 1行5列，元素全是1
print(b)
print(a.shape)
