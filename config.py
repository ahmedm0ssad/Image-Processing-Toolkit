"""
Configuration file for Image Processing Toolkit
Adjust these parameters to customize the processing behavior.
"""

# Circle Detection Parameters
CIRCLE_DETECTION = {
    "gaussian_blur_kernel": (5, 5),
    "gaussian_blur_sigma": 0,
    "threshold_value": 145,
    "threshold_max": 255,
    "threshold_type": "THRESH_BINARY_INV",
    "morphology_kernel_size": (5, 5),
    "morphology_kernel_type": "MORPH_ELLIPSE",
    "morphology_iterations": 1,
    "hough_dp": 1,
    "hough_min_dist": 50,
    "hough_param1": 100,
    "hough_param2": 30,
    "hough_min_radius": 19,
    "hough_max_radius": 100
}

# Color Segmentation Parameters
COLOR_SEGMENTATION = {
    "color_ranges": {
        "Blue": [[105, 150, 100], [115, 255, 255]],
        "Green": [[40, 40, 40], [80, 255, 255]],
        "Orange": [[0, 70, 50], [20, 255, 255]],
        "White": [[0, 0, 230], [180, 20, 255]]
    },
    "morphology_kernel_size": (5, 5),
    "min_contour_area": 1000,
    "bounding_box_padding": 10
}

# Image Enhancement Parameters
IMAGE_ENHANCEMENT = {
    "clahe_clip_limit": 2.0,
    "clahe_tile_grid_size": (8, 8),
    "sharpen_kernel_standard": [
        [-1, -1, -1],
        [-1, 9, -1], 
        [-1, -1, -1]
    ],
    "sharpen_kernel_mild": [
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ],
    "sharpen_kernel_strong": [
        [-1, -2, -1],
        [-2, 13, -2],
        [-1, -2, -1]
    ]
}

# Noise Removal Parameters
NOISE_REMOVAL = {
    "bilateral_d": 9,
    "bilateral_sigma_color": 75,
    "bilateral_sigma_space": 75,
    "median_kernel_size": 5,
    "gaussian_kernel_size": (5, 5),
    "gaussian_sigma": 0,
    "frequency_domain_sigma": 50,
    "morphology_kernel_size": (2, 2),
    "morphology_iterations": 1
}

# Visual Enhancement Parameters
VISUAL_ENHANCEMENT = {
    "bilateral_d": 9,
    "bilateral_sigma_color": 75,
    "bilateral_sigma_space": 75,
    "clahe_clip_limit": 2.0,
    "clahe_tile_grid_size": (8, 8)
}

# Output Settings
OUTPUT_SETTINGS = {
    "image_quality": 95,
    "plot_dpi": 300,
    "figure_size": (15, 5),
    "save_intermediate_steps": True,
    "log_level": "INFO"
}

# File Paths
PATHS = {
    "input_directory": "media",
    "output_directory": "outputs",
    "log_file": "processing.log"
}
