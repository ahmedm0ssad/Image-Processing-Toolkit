#!/usr/bin/env python3
"""
Image Processing Toolkit
========================

A comprehensive image processing toolkit for various enhancement and analysis tasks.
This module provides functionality for:
1. Component extraction from images
2. Enhancement of blurry images
3. Noise removal from noisy images
4. Visual enhancement of challenging images

Author: Ahmed Mossad
Date: July 2025
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import io, color, restoration, filters, measure, segmentation, morphology
from scipy import ndimage
import os
import logging
from typing import Tuple, List, Optional, Union
from pathlib import Path


class ImageProcessingToolkit:
    """
    A comprehensive toolkit for image processing tasks including enhancement,
    noise removal, and component extraction.
    """
    
    def __init__(self, output_dir: str = "outputs"):
        """
        Initialize the ImageProcessingToolkit.
        
        Args:
            output_dir (str): Directory to save processed images and results
        """
        self.output_dir = Path(output_dir)
        self.setup_directories()
        self.setup_logging()
        
    def setup_directories(self):
        """Create necessary output directories."""
        directories = [
            self.output_dir,
            self.output_dir / "circle_detection",
            self.output_dir / "component_extraction", 
            self.output_dir / "image_enhancement",
            self.output_dir / "noise_removal",
            self.output_dir / "visual_enhancement"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            
    def setup_logging(self):
        """Setup logging configuration."""
        log_file = self.output_dir / "processing.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_image(self, image_path: str, color_mode: str = 'RGB') -> Optional[np.ndarray]:
        """
        Load an image from file path.
        
        Args:
            image_path (str): Path to the image file
            color_mode (str): Color mode - 'RGB', 'BGR', or 'GRAYSCALE'
            
        Returns:
            np.ndarray: Loaded image or None if failed
        """
        try:
            if color_mode == 'GRAYSCALE':
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            else:
                image = cv2.imread(image_path)
                if color_mode == 'RGB':
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if image is None:
                self.logger.error(f"Could not load image: {image_path}")
                return None
                
            self.logger.info(f"Successfully loaded image: {image_path}")
            return image
            
        except Exception as e:
            self.logger.error(f"Error loading image {image_path}: {str(e)}")
            return None
    
    def save_image(self, image: np.ndarray, filename: str, subfolder: str = "") -> bool:
        """
        Save an image to the output directory.
        
        Args:
            image (np.ndarray): Image to save
            filename (str): Name of the output file
            subfolder (str): Subfolder within output directory
            
        Returns:
            bool: True if saved successfully, False otherwise
        """
        try:
            save_path = self.output_dir / subfolder / filename
            
            # Convert RGB to BGR for OpenCV saving
            if len(image.shape) == 3:
                image_to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                image_to_save = image
                
            success = cv2.imwrite(str(save_path), image_to_save)
            if success:
                self.logger.info(f"Image saved: {save_path}")
                return True
            else:
                self.logger.error(f"Failed to save image: {save_path}")
                return False
                
        except Exception as e:
            self.logger.error(f"Error saving image: {str(e)}")
            return False
    
    def display_images(self, images: List[np.ndarray], titles: Optional[List[str]] = None, 
                      cmap: Optional[str] = None, save_name: Optional[str] = None,
                      subfolder: str = "") -> None:
        """
        Display multiple images side by side.
        
        Args:
            images (List[np.ndarray]): List of images to display
            titles (Optional[List[str]]): Titles for each image
            cmap (Optional[str]): Colormap for grayscale images
            save_name (Optional[str]): Name to save the comparison plot
            subfolder (str): Subfolder to save the plot
        """
        n_images = len(images)
        fig, axes = plt.subplots(1, n_images, figsize=(15, 5))
        
        if n_images == 1:
            axes = [axes]
        
        for i, (image, ax) in enumerate(zip(images, axes)):
            ax.imshow(image, cmap=cmap)
            if titles is not None and i < len(titles):
                ax.set_title(titles[i])
            ax.axis('off')
            
        plt.tight_layout()
        
        if save_name:
            save_path = self.output_dir / subfolder / f"{save_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Comparison plot saved: {save_path}")
            
        plt.show()
    
    def detect_circles(self, image_path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Detect circles in an image using Hough Circle Transform.
        
        Args:
            image_path (str): Path to the input image
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Original image and image with detected circles
        """
        self.logger.info("Starting circle detection...")
        
        # Load image
        original_image = self.load_image(image_path, 'RGB')
        if original_image is None:
            return None, None
        
        # Convert to grayscale
        gray = cv2.cvtColor(original_image, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Basic thresholding
        _, thresh = cv2.threshold(blurred, 145, 255, cv2.THRESH_BINARY_INV)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        
        # Detect circles using Hough Transform
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=100,
            param2=30,
            minRadius=19,
            maxRadius=100
        )
        
        # Create result image
        result_image = original_image.copy()
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            self.logger.info(f"Detected {len(circles)} circles")
            
            # Draw circles
            for (x, y, r) in circles:
                cv2.circle(result_image, (x, y), r, (0, 255, 0), 4)
                cv2.circle(result_image, (x, y), 3, (255, 0, 0), -1)
        else:
            self.logger.warning("No circles detected")
        
        # Save intermediate processing steps
        self.save_image(gray, "grayscale.png", "circle_detection")
        self.save_image(blurred, "blurred.png", "circle_detection")
        self.save_image(thresh, "threshold.png", "circle_detection")
        self.save_image(dilated, "dilated.png", "circle_detection")
        self.save_image(result_image, "circles_detected.png", "circle_detection")
        
        # Display results
        self.display_images(
            [gray, blurred, thresh, dilated],
            titles=['Grayscale', 'Blurred', 'Threshold', 'Dilated'],
            cmap='gray',
            save_name="processing_steps",
            subfolder="circle_detection"
        )
        
        self.display_images(
            [original_image, result_image],
            titles=['Original', 'Circles Detected'],
            save_name="circle_detection_result",
            subfolder="circle_detection"
        )
        
        return original_image, result_image
    
    def extract_components_by_color(self, image_path: str) -> None:
        """
        Extract components from an image based on color segmentation.
        
        Args:
            image_path (str): Path to the input image
        """
        self.logger.info("Starting color-based component extraction...")
        
        # Load image
        original_image = self.load_image(image_path, 'RGB')
        if original_image is None:
            return
        
        # Convert to BGR for OpenCV processing
        bgr_image = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
        hsv_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        
        # Define color ranges
        color_ranges = {
            'Blue': [np.array([105, 150, 100]), np.array([115, 255, 255])],
            'Green': [np.array([40, 40, 40]), np.array([80, 255, 255])],
            'Orange': [np.array([0, 70, 50]), np.array([20, 255, 255])],
            'White': [np.array([0, 0, 230]), np.array([180, 20, 255])]
        }
        
        self.save_image(original_image, "original.png", "component_extraction")
        
        for color_name, (lower, upper) in color_ranges.items():
            self.logger.info(f"Extracting {color_name} components...")
            
            # Create mask
            mask = cv2.inRange(hsv_image, lower, upper)
            
            # Clean mask
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 1000]
            
            if valid_contours:
                self.logger.info(f"Found {len(valid_contours)} {color_name} components")
                
                # Create color-specific directory
                color_dir = self.output_dir / "component_extraction" / color_name.lower()
                color_dir.mkdir(exist_ok=True)
                
                # Save mask
                self.save_image(mask, f"{color_name.lower()}_mask.png", f"component_extraction/{color_name.lower()}")
                
                # Extract each component
                for i, contour in enumerate(valid_contours):
                    component_mask = np.zeros_like(mask)
                    cv2.drawContours(component_mask, [contour], -1, 255, -1)
                    
                    component = original_image.copy()
                    component[component_mask == 0] = [0, 0, 0]
                    
                    # Crop to bounding box
                    x, y, w, h = cv2.boundingRect(contour)
                    padding = 10
                    x = max(0, x - padding)
                    y = max(0, y - padding)
                    w = min(component.shape[1] - x, w + 2*padding)
                    h = min(component.shape[0] - y, h + 2*padding)
                    component_cropped = component[y:y+h, x:x+w]
                    
                    # Save component
                    self.save_image(component_cropped, f"component_{i+1}.png", f"component_extraction/{color_name.lower()}")
    
    def enhance_blurry_image(self, image_path: str, method: str = "clahe_sharpening") -> Optional[np.ndarray]:
        """
        Enhance a blurry image using various techniques.
        
        Args:
            image_path (str): Path to the input image
            method (str): Enhancement method - "clahe_sharpening", "histogram_equalization"
            
        Returns:
            np.ndarray: Enhanced image
        """
        self.logger.info(f"Enhancing blurry image using {method}...")
        
        # Load image
        original_image = self.load_image(image_path, 'BGR')
        if original_image is None:
            return None
        
        # Convert to HSV for processing
        hsv_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV)
        
        if method == "clahe_sharpening":
            # Apply CLAHE to V channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            hsv_image[:, :, 2] = clahe.apply(hsv_image[:, :, 2])
            enhanced = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
            
            # Apply sharpening kernel
            sharpen_kernel = np.array([
                [-1, -1, -1],
                [-1, 9, -1],
                [-1, -1, -1]
            ], dtype="int")
            
            enhanced = cv2.filter2D(enhanced, -1, sharpen_kernel)
            
        elif method == "histogram_equalization":
            # Apply histogram equalization to V channel
            hsv_image[:, :, 2] = cv2.equalizeHist(hsv_image[:, :, 2])
            enhanced = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
        
        # Convert to RGB for display
        original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        
        # Save results
        filename_base = Path(image_path).stem
        self.save_image(enhanced_rgb, f"{filename_base}_enhanced.png", "image_enhancement")
        
        # Display comparison
        self.display_images(
            [original_rgb, enhanced_rgb],
            titles=['Original', f'Enhanced ({method})'],
            save_name=f"{filename_base}_enhancement_comparison",
            subfolder="image_enhancement"
        )
        
        return enhanced_rgb
    
    def remove_noise(self, image_path: str, method: str = "bilateral") -> Optional[np.ndarray]:
        """
        Remove noise from an image using various filtering techniques.
        
        Args:
            image_path (str): Path to the input image
            method (str): Noise removal method - "bilateral", "median", "gaussian"
            
        Returns:
            np.ndarray: Denoised image
        """
        self.logger.info(f"Removing noise using {method} filter...")
        
        # Load image
        original_image = self.load_image(image_path, 'RGB')
        if original_image is None:
            return None
        
        # Convert to grayscale for processing
        gray_image = cv2.cvtColor(original_image, cv2.COLOR_RGB2GRAY)
        
        if method == "bilateral":
            filtered = cv2.bilateralFilter(gray_image, 9, 75, 75)
        elif method == "median":
            filtered = cv2.medianBlur(gray_image, 5)
        elif method == "gaussian":
            filtered = cv2.GaussianBlur(gray_image, (5, 5), 0)
        else:
            self.logger.error(f"Unknown method: {method}")
            return None
        
        # Save results
        filename_base = Path(image_path).stem
        self.save_image(gray_image, f"{filename_base}_original.png", "noise_removal")
        self.save_image(filtered, f"{filename_base}_denoised_{method}.png", "noise_removal")
        
        # Display comparison
        self.display_images(
            [gray_image, filtered],
            titles=['Original', f'{method.capitalize()} Filtered'],
            cmap='gray',
            save_name=f"{filename_base}_noise_removal_{method}",
            subfolder="noise_removal"
        )
        
        return filtered
    
    def frequency_domain_filter(self, image_path: str, sigma: float = 50) -> Optional[np.ndarray]:
        """
        Apply frequency domain Gaussian filtering for noise removal.
        
        Args:
            image_path (str): Path to the input image
            sigma (float): Gaussian filter parameter
            
        Returns:
            np.ndarray: Filtered image
        """
        self.logger.info("Applying frequency domain Gaussian filtering...")
        
        # Load image
        original_image = self.load_image(image_path, 'GRAYSCALE')
        if original_image is None:
            return None
        
        # Apply frequency domain filtering
        rows, cols = original_image.shape
        x = np.arange(cols) - cols//2
        y = np.arange(rows) - rows//2
        x_grid, y_grid = np.meshgrid(x, y)
        d_squared = x_grid**2 + y_grid**2
        
        # Create Gaussian filter
        gaussian_filter = np.exp(-d_squared / (2 * sigma**2))
        
        # Apply filter in frequency domain
        f = np.fft.fft2(original_image)
        fshift = np.fft.fftshift(f)
        filtered_freq = fshift * gaussian_filter
        filtered_image = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered_freq)))
        filtered_image = filtered_image.astype(np.uint8)
        
        # Apply Otsu's thresholding
        _, binary = cv2.threshold(filtered_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological operations
        kernel = np.ones((2, 2), np.uint8)
        eroded = cv2.erode(binary, kernel, iterations=1)
        final_result = cv2.dilate(eroded, kernel, iterations=1)
        
        # Save results
        filename_base = Path(image_path).stem
        self.save_image(filtered_image, f"{filename_base}_freq_filtered.png", "noise_removal")
        self.save_image(final_result, f"{filename_base}_final_result.png", "noise_removal")
        
        # Display results
        self.display_images(
            [original_image, filtered_image, final_result],
            titles=['Original', 'Frequency Filtered', 'Final Result'],
            cmap='gray',
            save_name=f"{filename_base}_frequency_domain_filtering",
            subfolder="noise_removal"
        )
        
        return final_result
    
    def enhance_challenging_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Enhance challenging images with poor contrast or visibility.
        
        Args:
            image_path (str): Path to the input image
            
        Returns:
            np.ndarray: Enhanced image
        """
        self.logger.info("Enhancing challenging image...")
        
        # Load image using OpenCV directly for better error handling
        original_image = cv2.imread(image_path)
        if original_image is None:
            self.logger.error(f"Could not load the image. Please check the file path: {image_path}")
            return None
        
        # Create output directory if it doesn't exist
        output_dir = 'output_images'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            self.logger.info(f"Created output directory: {output_dir}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        cv2.imwrite(os.path.join(output_dir, 'newspaper_bilateral.png'), bilateral)
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(bilateral)
        cv2.imwrite(os.path.join(output_dir, 'newspaper_clahe.png'), clahe_img)
        
        # Display results in a 3-panel comparison
        plt.figure(figsize=(15, 6))
        
        plt.subplot(1, 3, 1)
        plt.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        plt.title('Original')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(bilateral, cmap='gray')
        plt.title('Bilateral Filtered')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(clahe_img, cmap='gray')
        plt.title('CLAHE Enhanced')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'newspaper_results.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        self.logger.info(f"Saved images to '{output_dir}' directory")
        
        return clahe_img
    
    def apply_strong_sharpening(self, image_path: str) -> Optional[np.ndarray]:
        """
        Apply strong sharpening to enhance image details.
        
        Args:
            image_path (str): Path to the input image
            
        Returns:
            np.ndarray: Sharpened image
        """
        self.logger.info("Applying strong sharpening...")
        
        # Load image
        original_image = self.load_image(image_path, 'BGR')
        if original_image is None:
            return None
        
        # Define strong sharpening kernel
        strong_sharpen_kernel = np.array([
            [-1, -2, -1],
            [-2, 13, -2],
            [-1, -2, -1]
        ], dtype="int")
        
        # Apply sharpening filter
        sharpened = cv2.filter2D(original_image, -1, strong_sharpen_kernel)
        
        # Convert to RGB for display
        original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        sharpened_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
        
        # Save results
        filename_base = Path(image_path).stem
        self.save_image(sharpened_rgb, f"{filename_base}_strongly_sharpened.png", "visual_enhancement")
        
        # Display comparison
        self.display_images(
            [original_rgb, sharpened_rgb],
            titles=['Original', 'Strongly Sharpened'],
            save_name=f"{filename_base}_strong_sharpening_comparison",
            subfolder="visual_enhancement"
        )
        
        return sharpened_rgb


def main():
    """
    Main function to demonstrate the image processing toolkit.
    """
    # Initialize the toolkit
    toolkit = ImageProcessingToolkit("outputs")
    
    # Define input images directory
    input_dir = Path("media")
    
    print("=" * 60)
    print("IMAGE PROCESSING TOOLKIT DEMONSTRATION")
    print("=" * 60)
    
    # Task 1: Component Extraction
    print("\n1. COMPONENT EXTRACTION")
    print("-" * 30)
    
    # Circle detection
    circle_image = input_dir / "7 circles.png"
    if circle_image.exists():
        print("Processing circle detection...")
        toolkit.detect_circles(str(circle_image))
    
    # Color-based component extraction
    covid_chart = input_dir / "Multi_objects_separation.jpeg"
    if covid_chart.exists():
        print("Processing component extraction...")
        toolkit.extract_components_by_color(str(covid_chart))
    
    # Task 2: Image Enhancement
    print("\n2. IMAGE ENHANCEMENT")
    print("-" * 30)
    
    # Building enhancement
    building_image = input_dir / "Building.jpg"
    if building_image.exists():
        print("Processing building enhancement...")
        toolkit.enhance_blurry_image(str(building_image), "clahe_sharpening")
    
    # Dog enhancement
    dog_image = input_dir / "Dog.jpeg"
    if dog_image.exists():
        print("Processing dog enhancement...")
        toolkit.enhance_blurry_image(str(dog_image), "clahe_sharpening")
    
    # Task 3: Noise Removal
    print("\n3. NOISE REMOVAL")
    print("-" * 30)
    
    # Text noise removal
    text_image = input_dir / "Text.jpeg"
    if text_image.exists():
        print("Processing text noise removal...")
        toolkit.frequency_domain_filter(str(text_image))
    
    # Rocket noise removal
    rocket_image = input_dir / "Rocket.jpeg"
    if rocket_image.exists():
        print("Processing rocket noise removal...")
        toolkit.remove_noise(str(rocket_image), "median")
    
    # Wind chart noise removal
    wind_chart = input_dir / "Noisy_1.png"
    if wind_chart.exists():
        print("Processing wind chart noise removal...")
        toolkit.remove_noise(str(wind_chart), "bilateral")
    
    # Task 4: Visual Enhancement
    print("\n4. VISUAL ENHANCEMENT")
    print("-" * 30)
    
    # Newspaper enhancement
    newspaper = input_dir / "Noisy_2.jpg"
    if newspaper.exists():
        print("Processing newspaper enhancement...")
        toolkit.enhance_challenging_image(str(newspaper))
    
    # Name plate enhancement
    name_plate = input_dir / "Name_plate.jpg"
    if name_plate.exists():
        print("Processing name plate enhancement...")
        toolkit.apply_strong_sharpening(str(name_plate))
    
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE!")
    print(f"Results saved to: {toolkit.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
