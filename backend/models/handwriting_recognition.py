import cv2
import numpy as np
import pytesseract
from PIL import Image
import re

class HandwritingRecognizer:
    def __init__(self):
        # Configure Tesseract path (update this based on your system)
        # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        pass
    
    def preprocess_image(self, image_path):
        """
        Preprocess the image for better OCR accuracy
        """
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise Exception(f"Could not read image at {image_path}")
            
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply adaptive thresholding or Otsu's
        # Otsu's thresholding is better for uniform lighting
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Denoise
        denoised = cv2.medianBlur(thresh, 3)
        
        # Deskew logic
        coords = np.column_stack(np.where(denoised > 0))
        if len(coords) > 0:
            angle = cv2.minAreaRect(coords)[-1]
            
            # Handle different OpenCV versions for minAreaRect angle
            if angle < -45:
                angle = -(90 + angle)
            elif angle > 45:
                angle = 90 - angle
            else:
                angle = -angle
                
            (h, w) = denoised.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(denoised, M, (w, h), 
                                     flags=cv2.INTER_CUBIC, 
                                     borderMode=cv2.BORDER_REPLICATE)
            return rotated
        
        return denoised

    
    def extract_text(self, image_path):
        """
        Extract handwritten text from image
        """
        try:
            # Preprocess image
            processed_img = self.preprocess_image(image_path)
            
            # Convert processed image to PIL format
            pil_img = Image.fromarray(processed_img)
            
            # Extract text using Tesseract
            # Configure Tesseract for handwritten text
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,!?-'
            
            extracted_text = pytesseract.image_to_string(pil_img, config=custom_config)
            
            # Clean the extracted text
            cleaned_text = self.clean_extracted_text(extracted_text)
            
            return cleaned_text
            
        except Exception as e:
            print(f"Error in text extraction: {str(e)}")
            return ""
    
    def clean_extracted_text(self, text):
        """
        Clean the extracted text
        """
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        # Trim whitespace
        text = text.strip()
        
        return text
    
    def batch_extract(self, image_paths):
        """
        Extract text from multiple images
        """
        results = {}
        for idx, path in enumerate(image_paths):
            results[f"answer_{idx+1}"] = self.extract_text(path)
        return results