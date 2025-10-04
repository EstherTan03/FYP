import sys
import time

import cv2
import numpy as np


def get_C(arg, c=None):
    # arg [B,G,R]
    if c == 'B':
        C = arg[:, :, 0] * 2 - arg[:, :, 1] - arg[:, :, 2]
        return C
    elif c == 'G':
        C = arg[:, :, 1] * 2 - arg[:, :, 0] - arg[:, :, 2]
        return C
    elif c == 'R':
        C = arg[:, :, 2] * 2 - arg[:, :, 0] - arg[:, :, 1]
        return C
    else:
        return False


img_array = cv2.imread("Dataset2/Train/A/A_43.bmp")  # Loads as BGR by default
normal_gray = cv2.imread("Dataset2/Train/A/A_43.bmp", cv2.IMREAD_GRAYSCALE)
normal_red = img_array[:, :, 2]

# gray = cv2.imread("Dataset2/Train/A/A_43.bmp", cv2.IMREAD_GRAYSCALE)
#
# # Pad with 10 pixels on all sides using constant black (0)
# padded = cv2.copyMakeBorder(
#     gray,
#     top=100, bottom=100, left=100, right=100,
#     borderType=cv2.BORDER_REPLICATE,
#     # value=127  # single value for grayscale
# )
#
# cv2.imshow("padded", padded)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# sys.exit()

# img_array = cv2.imread("Other Image/0Deg.png")
# img_array = cv2.imread("Other Image/Screenshot 2025-08-09 175254.png")
# print(img_array.shape)
# print(img_array.dtype)
# print(img_array)

# RGB format
# my_array = np.array([[255,255,255],[255,100,100],[255,0,0],[100,0,0],[0,0,0]],dtype=np.float16)
# my_array = np.array([[[0,255,0],[100,100,0],[255,0,0],[100,0,100],[0,0,255]],
#                     [[0,255,0],[100,100,0],[255,0,0],[100,0,100],[0,0,255]]],dtype=np.float16)
t0 = time.time()
my_array = img_array.astype(np.float16)
print(my_array.shape)
R = get_C(my_array, 'R')
# G = get_C(my_array, 'G')
# B = get_C(my_array, 'B')
# CY = B*0.5 + G*0.5
# print(f"r_np: {R}")
R_min = np.min(R)
R_max = np.max(R)
print(f"min: {R_min}, max: {R_max}")
cst = 255 / (R_max - R_min)
print(cst)

R1 = (R - R_min) * cst
R2 = R1.astype(np.uint8)
print(R2.dtype)

# use thresholding better? Yes
_, thresh = cv2.threshold(R2, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
print(stats)

area_min = 500
area_max = 2000

# area_min = 500
# area_max = 4000

for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] in range(area_min, area_max):
        print(f"found area {stats[i, cv2.CC_STAT_AREA]} in label {i}")

        region = thresh.copy()
        mask_inverted = (labels != i)
        region[mask_inverted] = 0
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rect = cv2.minAreaRect(contours[0])

        t1 = time.time()
        print(f"elapsed time: {t1 - t0}s")
        print(rect)
        (cx, cy), (w, h), angle = rect
        if h > w:
            angle = angle - 90
        print(f"angle rectify: {angle}")

        # rgb = cv2.cvtColor(R2, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(img_array, contours, 0, [0, 255, 0], 1)

        # cv2.imshow("Components", rgb)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        cv2.imwrite("Output Image/edge.bmp", R2)
        cv2.imwrite("Output Image/R2.bmp", img_array)
        cv2.imwrite("Output Image/normal_red.bmp", normal_red)

        break
