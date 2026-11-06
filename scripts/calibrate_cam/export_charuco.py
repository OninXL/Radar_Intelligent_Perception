"""
生成可用于标定的 ChArUco 棋盘图像，保存为 charuco_7x5.png
图片可直接打印在 A4 纸上（打印时不可进行任何缩放）用于标定
此处参数将与 scripts/calibrate_cam/calibrate_charuco.py 中的默认参数一致
若需修改标定板参数，请同时修改两个脚本中的参数
标定板参数：
    DICT_6X6_250、7 x 5 方格、20 mm 方格边长、14 mm ArUco 标记边长
"""

import cv2
from cv2 import aruco

dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
# (squaresX, squaresY), squareLength(mm), markerLength(mm), 字典
board = aruco.CharucoBoard((7, 5), 20, 14, dictionary)

# 输出图片分辨率 2000×1500，外围留白 20 像素
img = board.generateImage((2000, 1500), marginSize=20)
cv2.imwrite("output/calibration/charuco_7x5.png", img)
