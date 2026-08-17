"""
Utilities module for Image Processing Toolkit
Contains helper functions and common operations.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging
from typing import List, Tuple, Optional, Union


def validate_image_path(image_path: Union[str, Path]) -> bool:
    """
    Validate if an image path exists and has a valid extension.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        bool: True if valid, False otherwise
    """
    path = Path(image_path)
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    return path.exists() and path.suffix.lower() in valid_extensions


def create_comparison_plot(images: List[np.ndarray], 
                         titles: List[str],
                         save_path: Optional[str] = None,
                         cmap: Optional[str] = None,
                         figsize: Tuple[int, int] = (15, 5)) -> None:
    """
    Create a comparison plot of multiple images.
    
    Args:
        images: List of images to display
        titles: List of titles for each image
        save_path: Optional path to save the plot
        cmap: Colormap for grayscale images
        figsize: Figure size tuple
    """
    n_images = len(images)
    fig, axes = plt.subplots(1, n_images, figsize=figsize)
    
    if n_images == 1:
        axes = [axes]
    
    for i, (image, ax) in enumerate(zip(images, axes)):
        ax.imshow(image, cmap=cmap)
        if i < len(titles):
            ax.set_title(titles[i], fontsize=12, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logging.info(f"Comparison plot saved: {save_path}")
    
    plt.show()


def calculate_image_metrics(original: np.ndarray, processed: np.ndarray) -> dict:
    """
    Calculate quality metrics between original and processed images.
    
    Args:
        original: Original image
        processed: Processed image
        
    Returns:
        dict: Dictionary containing various metrics
    """
    # Ensure images are the same size
    if original.shape != processed.shape:
        processed = cv2.resize(processed, (original.shape[1], original.shape[0]))
    
    # Convert to grayscale if needed
    if len(original.shape) == 3:
        original_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    else:
        original_gray = original
        
    if len(processed.shape) == 3:
        processed_gray = cv2.cvtColor(processed, cv2.COLOR_RGB2GRAY)
    else:
        processed_gray = processed
    
    # Calculate MSE
    mse = np.mean((original_gray - processed_gray) ** 2)
    
    # Calculate PSNR
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    
    # Calculate SSIM (simplified version)
    mean_orig = np.mean(original_gray)
    mean_proc = np.mean(processed_gray)
    var_orig = np.var(original_gray)
    var_proc = np.var(processed_gray)
    cov = np.mean((original_gray - mean_orig) * (processed_gray - mean_proc))
    
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    
    ssim = ((2 * mean_orig * mean_proc + c1) * (2 * cov + c2)) / \
           ((mean_orig ** 2 + mean_proc ** 2 + c1) * (var_orig + var_proc + c2))
    
    return {
        'mse': mse,
        'psnr': psnr,
        'ssim': ssim,
        'mean_original': mean_orig,
        'mean_processed': mean_proc,
        'variance_original': var_orig,
        'variance_processed': var_proc
    }


def apply_histogram_equalization(image: np.ndarray, method: str = 'standard') -> np.ndarray:
    """
    Apply histogram equalization to an image.
    
    Args:
        image: Input image
        method: Type of equalization ('standard', 'clahe')
        
    Returns:
        np.ndarray: Equalized image
    """
    if len(image.shape) == 3:
        # Convert to HSV and equalize V channel
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        if method == 'clahe':
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        else:
            hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
        
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    else:
        if method == 'clahe':
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(image)
        else:
            return cv2.equalizeHist(image)


def create_morphology_kernel(shape: str, size: Tuple[int, int]) -> np.ndarray:
    """
    Create a morphological kernel.
    
    Args:
        shape: Kernel shape ('rect', 'ellipse', 'cross')
        size: Kernel size tuple
        
    Returns:
        np.ndarray: Morphological kernel
    """
    if shape == 'rect':
        return cv2.getStructuringElement(cv2.MORPH_RECT, size)
    elif shape == 'ellipse':
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)
    elif shape == 'cross':
        return cv2.getStructuringElement(cv2.MORPH_CROSS, size)
    else:
        return np.ones(size, np.uint8)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value if division by zero
        
    Returns:
        float: Result of division or default value
    """
    return numerator / denominator if denominator != 0 else default


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    """
    Ensure image is in uint8 format.
    
    Args:
        image: Input image
        
    Returns:
        np.ndarray: Image in uint8 format
    """
    if image.dtype != np.uint8:
        # Normalize to 0-255 range
        image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
    
    return image


def create_summary_report(processing_results: dict, output_path: str) -> None:
    """
    Create a summary report of processing results.
    
    Args:
        processing_results: Dictionary containing processing results
        output_path: Path to save the report
    """
    report_lines = [
        "# Image Processing Summary Report",
        f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Processing Results",
        ""
    ]
    
    for task, results in processing_results.items():
        report_lines.append(f"### {task}")
        
        if isinstance(results, dict):
            for key, value in results.items():
                if isinstance(value, (int, float)):
                    report_lines.append(f"- {key}: {value:.4f}")
                else:
                    report_lines.append(f"- {key}: {value}")
        else:
            report_lines.append(f"- Status: {results}")
        
        report_lines.append("")
    
    # Write report
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    logging.info(f"Summary report saved: {output_path}")


def detect_image_type(image: np.ndarray) -> str:
    """
    Detect the type of image based on its characteristics.
    
    Args:
        image: Input image
        
    Returns:
        str: Image type ('color', 'grayscale', 'binary')
    """
    if len(image.shape) == 2:
        unique_values = np.unique(image)
        if len(unique_values) <= 2:
            return 'binary'
        else:
            return 'grayscale'
    else:
        return 'color'


def auto_enhance_image(image: np.ndarray) -> np.ndarray:
    """
    Automatically enhance an image based on its characteristics.
    
    Args:
        image: Input image
        
    Returns:
        np.ndarray: Enhanced image
    """
    image_type = detect_image_type(image)
    
    if image_type == 'binary':
        # For binary images, just clean up with morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    
    elif image_type == 'grayscale':
        # Apply CLAHE for grayscale images
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        
        # Light sharpening
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        return enhanced
    
    else:  # color image
        # Convert to HSV and enhance V channel
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Apply CLAHE to V channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # Light sharpening
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        return enhanced


# Import pandas for timestamp if available, otherwise use datetime
try:
    import pandas as pd
except ImportError:
    import datetime
    # Create a simple timestamp class if pandas is not available
    class pd:
        class Timestamp:
            @staticmethod
            def now():
                return datetime.datetime.now()
