import numpy as np

#1.创建一维数组
a = np.array([1,2,3])
print("一维数组：",a,"形状：",a.shape)

#2.创建二维数组 (模拟灰度图)
gray = np.array([[100,150,200],[50,80,120]])
print("二维形状：",gray.shape)

#3.创建三维数组 （模拟彩色图）
color = np.zeros((2,3,3),dtype = np.uint8)
print("三维叔数组：",color.shape)

#4.索引和切片
date = np.array([[1,2,3],[4,5,6],[7,8,9]])
print("第一行：",date[0])
print("第一列：",date[:,0])
print("左上角2x2:\n",date[:2,:2])
