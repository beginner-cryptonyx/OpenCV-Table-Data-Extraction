# %%
# Installing required libraries
# %pip install numpy
# %pip install matplotlib
# %pip install opencv-python

# %%
# Importing the required libraries
import cv2
from matplotlib import pyplot as plt
import numpy as np
import os

# %%
# To display images inside jupyter notebook
%matplotlib inline

# %%
# Class for bounding boxes
class BoundingBox():
    def __init__(self, cv2_bounding_box:cv2.typing.Rect|tuple) -> None:
        # Unpacking x,y (top left) and the height and width from (x,y) of the entire box
        (x,y,width,height) = cv2_bounding_box
        self.top_left = (x,y)
        self.top_right = (x+width,y)
        self.bottom_right = (x+width,y+height)
        self.bottom_left = (x,y+height)
        self.width:int|float = width
        self.height:int|float = height
        self.area:int|float = height*width
    


    def rect(self, surface:cv2.typing.MatLike, color:tuple[int,int,int], thickness=1) -> None:
        cv2.rectangle(surface, self.top_left, self.bottom_right, color, thickness)
    
    def deconstruct(self) -> list[tuple[int, int]]: 
        return [self.top_left, self.top_right, self.bottom_right, self.bottom_left]

# %%
# Function to export images
def export(source:np.ndarray, stage:str, sub_stage:int, part:int|float, view:int|None = None):
    
    base_path = f"./output/processor/{stage}/{stage}{sub_stage}"
    os.makedirs(base_path, exist_ok=True)  # Ensure the directory exists
    
    if view is not None and view in {0, 1}:
        view_suffix = " user view" if view == 1 else " system view"
    else:
        view_suffix = ""
    
    # Construct the filename 
    part_str = f"{stage}{sub_stage}" if part == 0 else f"{stage}{sub_stage}.{str(part)}"
    filename = f"{base_path}/{part_str}{view_suffix}.png"
    
    # Save the image
    cv2.imwrite(filename, source)

# %%
# Loading the image  (A)
original_image = cv2.imread("./output/extraction/page_24.png", cv2.IMREAD_COLOR)
export(original_image, 'A',0,0)

# %% [markdown]
# # STAGE A: PERSPECTIVE CORRECTION

# %% [markdown]
# ## Stage A1

# %%
# Greyscale the Image (A1.1)
greyscale_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
export(greyscale_image, 'A', 1, 1)

# %%
gaussian = False

if gaussian:
    # Gaussian Thresholded Image (A1.2)
    blurred_image = cv2.GaussianBlur(greyscale_image, (1,1), 0)
    ret, threshed_image = cv2.threshold(blurred_image, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
else:
    ret, threshed_image = cv2.threshold(greyscale_image, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

export(threshed_image, 'A', 1, 2)

# %%
# Invert the image
inverted_image = cv2.bitwise_not(threshed_image)
export(inverted_image, 'A', 1, 3)

# %%
# Dilating the image
kernel_size = 7
kernel = np.ones((kernel_size,kernel_size))
dilated_image = cv2.dilate(inverted_image, kernel, iterations=1)
export(dilated_image, "A", 1, 4)

# %% [markdown]
# ## Stage A2

# %%
# Get Contours of image (A2.1)
contoured_image = dilated_image.copy()
placeholder = cv2.cvtColor(contoured_image, cv2.COLOR_GRAY2BGR)

contours = cv2.findContours(contoured_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contours = contours[0]

cv2.drawContours(placeholder, contours, -1, (0,255,0), 1)
export(placeholder, "A", 2, 1, 0)

placeholder = original_image.copy()
cv2.drawContours(placeholder, contours, -1, (0,255,0), 1)
export(placeholder, "A", 2, 1, 1)

# %%
# Convert contours to bounding rectangles (A2.2)
placeholder = cv2.cvtColor(contoured_image, cv2.COLOR_GRAY2BGR)
image_with_rect_contours = dilated_image.copy()
rectangular_contours:list[BoundingBox] = []

for contour in contours:
    cv2_bound = cv2.boundingRect(contour)
    bounding_box = BoundingBox(cv2_bound)
    rectangular_contours.append(bounding_box)

for contour in rectangular_contours:
    contour.rect(placeholder, (0,255,0))
export(placeholder, "A", 2, 2, 0)

placeholder = original_image.copy()
for contour in rectangular_contours:
    contour.rect(placeholder, (0,255,0))

# %%
export(placeholder, "A", 2, 2, 1)

# %%
# Find the table via getting the areas (A2.3)

# sorting all bounding boxes by area
rectangular_contours_by_area = sorted(rectangular_contours, key=lambda bounding_box: bounding_box.area, reverse=True)

# Get the frame of table
placeholder = original_image.copy()
table_frame = rectangular_contours_by_area[1] # Second largest frame is the table (based on trial and error)
table_frame.rect(placeholder, (0,255,0), 4)

export(placeholder, "A", 2, 3)

# %% [markdown]
# ## Stage A3

# %%
# Convert Bounding box into a numpy array with all corner points of the table

source_points = np.array(table_frame.deconstruct(), dtype=np.float32)

corrected_width = int(table_frame.width)
corrected_height = int(table_frame.height)

destination_points = np.array(
    [
        [0,0],
        [corrected_width-1, 0],
        [corrected_width-1, corrected_height-1],
        [0, corrected_height-1]
    ],
    dtype=np.float32
)

matrix = cv2.getPerspectiveTransform(source_points, destination_points)
corrected_image = cv2.warpPerspective(inverted_image, matrix, (corrected_width, corrected_height))

# %%
export(corrected_image, "A", 3, 0)

# %% [markdown]
# ## Stage A4

# %%
# Adding padding
image_height = corrected_image.shape[0]
padding = int(image_height * 0.05)

corrected_image = cv2.copyMakeBorder(corrected_image, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=[255,255,255])

# %%
export(corrected_image, "A", 4, 0)

# %% [markdown]
# # Stage B

# %% [markdown]
# ## Stage B1

# %%
# Eroding all Horizontal Lines
image = corrected_image.copy()
horizontal_kernel = np.array([[1,1,1,1,1,1]])

horizontally_eroded_image = cv2.erode(image, horizontal_kernel, iterations=5)

horizontally_eroded_image = cv2.dilate(horizontally_eroded_image, horizontal_kernel, iterations=13)

# %%
export(horizontally_eroded_image, "B", 1, 0)

# %% [markdown]
# ## Stage B2

# %%
# Eroding all Vertical Lines
vertical_kernel = np.array([[1],
            [1],
            [1],
            [1],
            [1],
            [1],])

vertically_eroded_image = cv2.erode(image, vertical_kernel, iterations=5)
vertically_eroded_image = cv2.dilate(vertically_eroded_image, vertical_kernel, iterations=13)

# %%
export(vertically_eroded_image, "B", 2, 0)

# %% [markdown]
# ## Stage B3

# %%
# Combining vertical and horizontal erosion 
eroded_image = cv2.add(vertically_eroded_image, horizontally_eroded_image)

# %%
export(eroded_image, "B", 3, 0)

# %%
# Make lines thicker
kernel = np.ones((5,5), dtype=np.uint8)

dilated_eroded_image = cv2.dilate(eroded_image, kernel, iterations=2)

# %%
export(dilated_eroded_image, "B", 3, 1)

# %% [markdown]
# ## Stage B4

# %%
# Subtracting the lines from the image
image = cv2.subtract(corrected_image, dilated_eroded_image)

# %%
export(image, "B", 4, 0)

# %% [markdown]
# ## Stage B5

# %%
# Enlarging the image
image_height, image_width = image.shape[0], image.shape[1]

enlarged_image = cv2.resize(image, (image_width * 3, image_height * 3), interpolation=cv2.INTER_NEAREST)

# %%
export(enlarged_image, "B", 5, 0)

# %%
image = enlarged_image

# %% [markdown]
# ## Stage B6

# %%
# Removing line fragments
# fragment_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1,1))
# # fragment_kernel = np.ones((1,1), dtype=np.int8)
# defragmented_image = cv2.erode(image, kernel, iterations=1)
# defragmented_image = cv2.dilate(defragmented_image, kernel, iterations=1)
# image = defragmented_image

# %%
# export(image, "B", 6, 0)

# %% [markdown]
# # Stage C

# %% [markdown]
# ## Stage C1

# %%
# Converting words to blobs
word_kernel = np.array([
            [1,1,1,1,1,1,1,1],
            [1,1,1,1,1,1,1,1],
            [1,1,1,1,1,1,1,1]
    ])

image = cv2.dilate(image, word_kernel, iterations=2)

export(image, "C", 1, 1)

# %%
# fill in any gaps
kernel =  np.ones((3,3), np.uint8)
image = cv2.dilate(image, kernel, iterations=3)

export(image, "C", 1, 2)

# %% [markdown]
# ##  Stage C2

# %%
# Finding all contours
contours = cv2.findContours(image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contours = contours[0]

# draw all contours
placeholder = enlarged_image.copy()
placeholder = cv2.cvtColor(placeholder, cv2.COLOR_GRAY2BGR)
cv2.drawContours(placeholder, contours, -1, (0,255,0))

export(placeholder, "C", 2, 0, 0)


