# %%
# Installing required libraries
# %pip install numpy
# %pip install matplotlib
# %pip install opencv-python
# %pip install scipy

# %%
# Importing the required libraries
import cv2
from matplotlib import pyplot as plt
import numpy as np
from scipy import stats
from typing import Sequence
import os

# %%
# To display images inside jupyter notebook
%matplotlib inline

# %%
# Class for bounding boxes
class BoundingBox:
    def __init__(self, cv2_bounding_box: cv2.typing.Rect | tuple) -> None:
        # Unpacking x,y (top left) and the height and width from (x,y) of the entire box
        (x, y, width, height) = cv2_bounding_box
        self.top_left = (x, y)
        self.top_right = (x + width, y)
        self.bottom_right = (x + width, y + height)
        self.bottom_left = (x, y + height)
        self.width: int | float = width
        self.height: int | float = height
        self.area: int | float = height * width

    def rect(
        self, surface: cv2.typing.MatLike, color: tuple[int, int, int], thickness=1
    ) -> None:
        cv2.rectangle(surface, self.top_left, self.bottom_right, color, thickness)

    def deconstruct(self) -> list[tuple[int, int]]:
        return [self.top_left, self.top_right, self.bottom_right, self.bottom_left]

# %%
# Class for container of all bounding box
class BoundingBoxContainer:
    def __init__(self, hitboxes: list[BoundingBox] = []) -> None:
        self.hitboxes = hitboxes

    def map_contours(
        self, contours: Sequence[cv2.typing.MatLike], erase_content: bool = True
    ) -> None:
        if erase_content:
            self.hitboxes = []

        for contour in contours:
            cv2_bound = cv2.boundingRect(contour)
            bounding_box = BoundingBox(cv2_bound)
            self.hitboxes.append(bounding_box)

    def calculate_statistical_values(self, values: list[float | int]) -> dict[str, float]:
        if not values:  # Check if values is empty or None
            raise ValueError("No numerical data present")

        mean = np.mean(values)
        mode_result = stats.mode(values, keepdims=True)
        mode = float(mode_result.mode[0]) if mode_result.mode.size > 0 else float("nan")
        max_value = max(values)
        min_value = min(values)
        value_range = max_value - min_value
        variance = np.var(values)
        std_dev = np.std(values)
        median = np.median(values)
        total_sum = sum(values)

        return {
            "mean": float(mean),
            "mode": mode,
            "range": float(value_range),
            "max": float(max_value),
            "min": float(min_value),
            "variance": float(variance),
            "std_dev": float(std_dev),
            "median": float(median),
            "sum": float(total_sum),
        }

    def calculate_area_stats(self) ->  dict[str, float]:
        self.areas: list[float | int] = []
        for hitbox in self.hitboxes:
            area = hitbox.area
            self.areas.append(area)
        data = self.calculate_statistical_values(self.areas)
        return data

    def calculate_height_stats(self) -> dict[str, float]:
        self.heights: list[float | int] = []
        for hitbox in self.hitboxes:
            height = hitbox.height
            self.heights.append(height)
        data = self.calculate_statistical_values(self.heights)
        return data

    def draw(
        self,
        surface: cv2.typing.MatLike,
        color: tuple[int, int, int],
        thickness: int = 1,
    ) -> cv2.typing.MatLike:
        surface = cv2.cvtColor(surface, cv2.COLOR_GRAY2BGR)
        for hitbox in self.hitboxes:
            hitbox.rect(surface, color, thickness=thickness)
        return surface

    def insert(self, index: int, hitbox: BoundingBox) -> None:
        self.hitboxes.insert(index, hitbox)

    # Allow direct indexing
    def __getitem__(self, index: int) -> BoundingBox:
        return self.hitboxes[index]

    # Optional: Allow setting items via index
    def __setitem__(self, index: int, value: BoundingBox) -> None:
        if isinstance(value, BoundingBox):
            self.hitboxes[index] = value
        else:
            raise TypeError("Value must be an instance of BoundingBox")

    # Optional: Allow getting the length of the container
    def __len__(self) -> int:
        return len(self.hitboxes)

    def delete(self, bounding_box: BoundingBox) -> None:
        self.hitboxes.remove(bounding_box)

# %%
# Function to export images
def export(
    source: np.ndarray,
    stage: str,
    sub_stage: int,
    part: int | float,
    view: int | None = None,
):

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
export(original_image, "A", 0, 0)

# %% [markdown]
# # STAGE A: PERSPECTIVE CORRECTION
# 

# %% [markdown]
# ## Stage A1
# 

# %%
# Greyscale the Image (A1.1)
greyscale_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
export(greyscale_image, "A", 1, 1)

# %%
gaussian = False

if gaussian:
    # Gaussian Thresholded Image (A1.2)
    blurred_image = cv2.GaussianBlur(greyscale_image, (1, 1), 0)
    ret, threshed_image = cv2.threshold(
        blurred_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
else:
    ret, threshed_image = cv2.threshold(
        greyscale_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

export(threshed_image, "A", 1, 2)

# %%
# Invert the image
inverted_image = cv2.bitwise_not(threshed_image)
export(inverted_image, "A", 1, 3)

# %%
# Dilating the image
kernel_size = 7
kernel = np.ones((kernel_size, kernel_size))
dilated_image = cv2.dilate(inverted_image, kernel, iterations=1)
export(dilated_image, "A", 1, 4)

# %% [markdown]
# ## Stage A2
# 

# %%
# Get Contours of image (A2.1)
contoured_image = dilated_image.copy()
placeholder = cv2.cvtColor(contoured_image, cv2.COLOR_GRAY2BGR)

contours = cv2.findContours(contoured_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contours = contours[0]

cv2.drawContours(placeholder, contours, -1, (0, 255, 0), 1)
export(placeholder, "A", 2, 1, 0)

placeholder = original_image.copy()
cv2.drawContours(placeholder, contours, -1, (0, 255, 0), 1)
export(placeholder, "A", 2, 1, 1)

# %%
# Convert contours to bounding rectangles (A2.2)
placeholder = cv2.cvtColor(contoured_image, cv2.COLOR_GRAY2BGR)
image_with_rect_contours = dilated_image.copy()
rectangular_contours: list[BoundingBox] = []

for contour in contours:
    cv2_bound = cv2.boundingRect(contour)
    bounding_box = BoundingBox(cv2_bound)
    rectangular_contours.append(bounding_box)

for contour in rectangular_contours:
    contour.rect(placeholder, (0, 255, 0))
export(placeholder, "A", 2, 2, 0)

placeholder = original_image.copy()
for contour in rectangular_contours:
    contour.rect(placeholder, (0, 255, 0))

# %%
export(placeholder, "A", 2, 2, 1)

# %%
# Find the table via getting the areas (A2.3)

# sorting all bounding boxes by area
rectangular_contours_by_area = sorted(
    rectangular_contours, key=lambda bounding_box: bounding_box.area, reverse=True
)

# Get the frame of table
placeholder = original_image.copy()
table_frame = rectangular_contours_by_area[
    1
]  # Second largest frame is the table (based on trial and error)
table_frame.rect(placeholder, (0, 255, 0), 4)

export(placeholder, "A", 2, 3)

# %% [markdown]
# ## Stage A3
# 

# %%
# Convert Bounding box into a numpy array with all corner points of the table

source_points = np.array(table_frame.deconstruct(), dtype=np.float32)

corrected_width = int(table_frame.width)
corrected_height = int(table_frame.height)

destination_points = np.array(
    [
        [0, 0],
        [corrected_width - 1, 0],
        [corrected_width - 1, corrected_height - 1],
        [0, corrected_height - 1],
    ],
    dtype=np.float32,
)

matrix = cv2.getPerspectiveTransform(source_points, destination_points)
corrected_image_inverted = cv2.warpPerspective(
    inverted_image, matrix, (corrected_width, corrected_height)
)

corrected_image = cv2.warpPerspective(
    greyscale_image, matrix, (corrected_width, corrected_height)
)

export(corrected_image_inverted, "A", 3, 0, 0)
export(corrected_image, "A", 3, 0, 1)

# %% [markdown]
# ## Stage A4
# 

# %%
# Adding padding
image_height = corrected_image_inverted.shape[0]
padding = int(image_height * 0.05)

corrected_image_inverted = cv2.copyMakeBorder(
    corrected_image_inverted,
    padding,
    padding,
    padding,
    padding,
    cv2.BORDER_CONSTANT,
    value=[255, 255, 255],
)

corrected_image = cv2.copyMakeBorder(
    corrected_image,
    padding,
    padding,
    padding,
    padding,
    cv2.BORDER_CONSTANT,
    value=[255, 255, 255],
)

# %%
export(corrected_image_inverted, "A", 4, 0, 0)
export(corrected_image, "A", 4, 0, 1)

# %% [markdown]
# # Stage B
# 

# %% [markdown]
# ## Stage B1
# 

# %%
# Eroding all Horizontal Lines
image = corrected_image_inverted.copy()

# Grey Scale
# image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Thresh
ret, image = cv2.threshold(image, 127, 255, type=cv2.THRESH_BINARY)

export(image, "B", 1, 0)

# %% [markdown]
# ## Stage B2
# 

# %%
horizontal_kernel = np.array([[1, 1, 1, 1, 1, 1]])

horizontally_eroded_image = cv2.erode(image, horizontal_kernel, iterations=5)

horizontally_eroded_image = cv2.dilate(
    horizontally_eroded_image, horizontal_kernel, iterations=13
)
export(horizontally_eroded_image, "B", 2, 0)

# %% [markdown]
# ## Stage B3
# 

# %%
# Eroding all Vertical Lines
vertical_kernel = np.array([[1], [1], [1], [1], [1], [1], [1]])

vertically_eroded_image = cv2.erode(image, vertical_kernel, iterations=5)
vertically_eroded_image = cv2.dilate(
    vertically_eroded_image, vertical_kernel, iterations=13
)

export(vertically_eroded_image, "B", 3, 0)

# %% [markdown]
# ## Stage B4
# 

# %%
# Combining vertical and horizontal erosion
eroded_image = cv2.add(vertically_eroded_image, horizontally_eroded_image)

# %%
# Make lines thicker
kernel = np.ones((5, 5), dtype=np.uint8)

dilated_eroded_image = cv2.dilate(eroded_image, kernel, iterations=2)

export(dilated_eroded_image, "B", 4, 1)

# %% [markdown]
# ## Stage B5
# 

# %%
# Subtracting the lines from the image
image = cv2.subtract(image, dilated_eroded_image)

export(image, "B", 5, 0)

# %% [markdown]
# ## Stage B6
# 

# %%
# Enlarging the image
image_height, image_width = image.shape[0], image.shape[1]

enlarged_image_inverted = cv2.resize(
    image, (image_width * 3, image_height * 3), interpolation=cv2.INTER_NEAREST
)

enlarged_image = cv2.resize(
    corrected_image,
    (image_width * 3, image_height * 3),
    interpolation=cv2.INTER_NEAREST,
)

# %%
export(enlarged_image_inverted, "B", 6, 0, 0)
export(enlarged_image, "B", 6, 0, 1)

# %%
image = enlarged_image_inverted.copy()

# %% [markdown]
# ## Stage B6
# 

# %%
# # Defragment via standard deviation:

# std_dev_multiplier = 0.9
# placeholder = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

# export(placeholder, "B", 6, 0)

# # threshold image to remove weird grey pixels
# ret, threshed_image = cv2.threshold(image,0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

# export(threshed_image, "B", 6, 1)

# # dilate_image
# dilated_image = cv2.dilate(threshed_image, np.ones((2,2), dtype=np.int8), iterations=10)

# export(dilated_image, "B", 6, 2)

# # find all contours
# contours = cv2.findContours(dilated_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# contours = contours[0]

# placeholder = cv2.cvtColor(threshed_image, cv2.COLOR_GRAY2BGR)

# bounding_boxes = []
# box_areas = []
# for contour in contours:
#     bounding_box=cv2.boundingRect(contour)
#     bounding_box = BoundingBox(bounding_box)
#     bounding_boxes.append(bounding_box)
#     box_areas.append(bounding_box.area)

#     bounding_box.rect(placeholder, color=(255,255,0))


# export(placeholder, "B", 6, 3)

# mean_area = np.mean(box_areas)
# std_area = np.std(box_areas)


# # keep ±1.2σ accurate rects and remove the rest
# lower_bound_areas = mean_area - (std_dev_multiplier * std_area)
# upper_bound_areas = mean_area + (std_dev_multiplier * std_area)

# placeholder = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

# for contour in contours:
#     bounding_box=cv2.boundingRect(contour)
#     bounding_box = BoundingBox(bounding_box)
#     bounding_boxes.append(bounding_box)
#     # print(bounding_box.area)

#     if bounding_box.area >=lower_bound_areas and bounding_box.area <=upper_bound_areas:
#         bounding_box.rect(placeholder, (255,255,0))

# export(placeholder, "B", 6, 4)
# export(image, "B", 6, 0)
kernel = np.ones((2, 2), dtype=np.int8)

enlarged_image_inverted = cv2.morphologyEx(
    enlarged_image_inverted, cv2.MORPH_CLOSE, kernel=kernel, iterations=1
)

# %% [markdown]
# # Stage C
# 

# %% [markdown]
# ## Stage C1
# 

# %%
# Converting words to blobs
word_kernel = np.array(
    [[1, 1, 1, 1, 1, 1, 1, 1, 1],
     [1, 1, 1, 1, 1, 1, 1, 1, 1],
     [1, 1, 1, 1, 1, 1, 1, 1, 1]]
)

image = cv2.dilate(enlarged_image_inverted, word_kernel, iterations=2)

export(image, "C", 1, 1)

# %%
# fill in any gaps
kernel = np.ones((3, 3), np.uint8)
image = cv2.dilate(image, kernel, iterations=3)

export(image, "C", 1, 2)

# %% [markdown]
# ## Stage C2
# 

# %%
# Finding all contours
contours, _ = cv2.findContours(image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)


# draw all contours
placeholder = enlarged_image_inverted.copy()
placeholder = cv2.cvtColor(placeholder, cv2.COLOR_GRAY2BGR)
cv2.drawContours(placeholder, contours, -1, (0, 255, 0))
export(placeholder, "C", 2, 0, 0)

# image = cv2.bitwise_not(image)
placeholder = cv2.cvtColor(enlarged_image, cv2.COLOR_GRAY2BGR)
cv2.drawContours(placeholder, contours, -1, (0, 255, 0))
export(placeholder, "C", 2, 0, 1)

# %% [markdown]
# ## Stage C3
# 

# %%
# Boxing all contours
inverted_image = image = cv2.cvtColor(
    enlarged_image_inverted.copy(), cv2.COLOR_GRAY2BGR
)


word_bounding_boxes = BoundingBoxContainer()

word_bounding_boxes.map_contours(contours)

placeholder = word_bounding_boxes.draw(enlarged_image_inverted, (0,255,0))
export(placeholder, "C", 3, 0, 0)

placeholder = word_bounding_boxes.draw(enlarged_image, (0,255,0))
export(placeholder, "C", 3, 0, 1)

print(len(word_bounding_boxes))

# %% [markdown]
# ## Stage C4: Removing un-necessary boxes
# 

# %%
# Removing short boxes

height_stats = word_bounding_boxes.calculate_height_stats()

print(height_stats)
# set minimum requirements
filter_height = height_stats["std_dev"] / 1.5
print(filter_height)
# removing all incorrectly identified boxes
for word_hitbox in word_bounding_boxes:
    if word_hitbox.height < filter_height:
        word_bounding_boxes.delete(word_hitbox)

placeholder = word_bounding_boxes.draw(enlarged_image, (255,255,0))
print(len(word_bounding_boxes))
export(placeholder, "C", 4, 1)

# %%


# %%
# Removing boxes with inappropriate areas
area_stats = word_bounding_boxes.calculate_area_stats()

mean_area = area_stats["mean"]
std_dev = area_stats["std_dev"]

filter_small_area = std_dev / 3
filter_large_area = std_dev * 6

print(area_stats, filter_small_area, filter_large_area)
for word_hitbox in word_bounding_boxes:
    if word_hitbox.area < filter_small_area or word_hitbox.area > filter_large_area:
        word_bounding_boxes.delete(word_hitbox)

placeholder = word_bounding_boxes.draw(enlarged_image, (255,255,0))

export(placeholder, "C", 4, 2)


