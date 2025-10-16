import torch
import numpy as np

# 先用numpy创建数组

#全是0的数组
x = np.zeros(5,dtype=int)
print(x)

a = torch.from_numpy(x)
print(a)

b = torch.linspace(0,1,5)
print(b)

#定义稀疏张量
#相当与在4*4的张量中，位置（0.0）（1.1） （2.2）的位置值分别为0，1，2
i = torch.tensor([[0,1,2,],[0,1,2]])
v = torch.tensor([0,1,2])
c = torch.sparse_coo_tensor(i,v,(4,4))
#将稀疏张量转为稠密张量
d = c.to_dense()
print(c)
print(d)

a = torch.ones(1,2,3,4)
print(a)
print()
#tenor运算

a = torch.randn(2,3)
b= torch.randn(2,3)

print("tensor",a)
print("tensor",b)
print()
print(a+b)
print(a.add(b))
print(torch.add(a,b))
print("tensor:a",a)
#加了下划线，会改变a的值
print(a.add_(b))
print("tensor:a",a)

#运算中的广播机制 满足右对齐
# 即维度不相等，从右边要往左相等或有一个为一,到后面不够的补1
print()
print()
a = torch.randn(2,1,1)
b = torch.randn(3)

print(a)
print(b)
print()
#相当于（2，1，1）+（1，1，3）的张量
print(a+b)
print((a+b).shape)


#取整取余等操作
print()
print()
print("=====取数操作====")
a = torch.randn(2,2)
a = a * 10
print(a)

print(torch.floor(a)) #向下取整
print(torch.ceil(a))  #向上取整
print(torch.round(a)) #舍入 到最近的偶数
print(torch.trunc(a)) #舍弃小数部分
print(torch.frac(a)) #保存小数部分
