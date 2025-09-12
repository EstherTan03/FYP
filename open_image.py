import sys

import cv2

path = "C:/HelicoilDataset3/HelicoilDataset3/"
img = "B2.bmp"
gray = cv2.imread(path+"Original Image/"+img, cv2.IMREAD_GRAYSCALE)

# Pad with 10 pixels on all sides using constant black (0)
padded = cv2.copyMakeBorder(
    gray,
    top=100, bottom=100, left=100, right=100,
    borderType=cv2.BORDER_REPLICATE,
    # value=127  # single value for grayscale
)

# cv2.imshow("padded", padded)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

cv2.imwrite(path+"Padded Image/"+img, padded)

