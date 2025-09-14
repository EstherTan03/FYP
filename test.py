import os

from PIL.ImageQt import QPixmap

import Classification

file_name = Classification.Feature.filename

img = QPixmap(file_name)   # works if file_name is an absolute path
print(img)

item = "C:/Users/behxi/PycharmProjects/Software/pythonProject2/Dataset/Validate/A/A_4.bmp"
filename = os.path.basename(item)

print(filename + "JJKKK")

