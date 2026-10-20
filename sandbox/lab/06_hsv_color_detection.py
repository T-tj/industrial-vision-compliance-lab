import cv2
import numpy as np

#1.读取图片
img = cv2.imread("sandbox/data/workers.jpg")
if img is None:
    print("读取失败，请检查路径")
    exit()

#2.将 BGR 转换为 HSV 空间
hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)

#3.定义黄色的 HSV 范围（根据经验预设）
# H: 20-35 之间通常是黄色
# S: 100-255 保证颜色够鲜艳
# V: 100-255 保证亮度足够
lower_yellow = np.array([20,100,200])
upper_yellow = np.array([30,255,255])

#4.根据范围生成掩码（Mask,本质上是一张单通道的灰度图）：在范围内的变白(255),在范围外的变黑(0)
Mask = cv2.inRange(hsv,lower_yellow,upper_yellow)

#5.用掩码提取原图中的黄色区域
# bitwise_and 会把 mask 黑色的地方对应的原图全部抹黑，只保留白色地方对应的原图
result = cv2.bitwise_and(img,img,mask = Mask)

#6.保存结果
cv2.imwrite("sandbox/output/yellow_mask.jpg",Mask)      #纯黑白掩码图
cv2.imwrite('sandbox/output/yellow_result.jpg',result)  #只有黄色区域的图
print("已保存 yellow_mask.jpg 和 yellow_result.jpg")