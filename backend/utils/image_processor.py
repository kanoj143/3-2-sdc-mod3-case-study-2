import cv2
import numpy as np
from PIL import Image
import os

class ImageProcessor:
    def __init__(self):
        pass
    
    def enhance_image(self, image_path, output_path=None):
        """
        Enhance image quality for better OCR
        """
        # Read image
        img = cv2.imread(image_path)
        
        # Increase contrast
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l,a,b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Sharpen
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        if output_path:
            cv2.imwrite(output_path, sharpened)
            return output_path
        
        return sharpened
    
    def split_exam_sheets(self, image_path, output_dir):
        """
        Split multiple exam sheets from a single image
        """
        img = cv2.imread(image_path)
        height, width = img.shape[:2]
        
        # Assuming each sheet is roughly half of the image
        # Adjust based on your exam sheet layout
        sheets = []
        
        # Top half
        top_sheet = img[0:height//2, 0:width]
        top_path = os.path.join(output_dir, 'sheet_top.jpg')
        cv2.imwrite(top_path, top_sheet)
        sheets.append(top_path)
        
        # Bottom half
        bottom_sheet = img[height//2:height, 0:width]
        bottom_path = os.path.join(output_dir, 'sheet_bottom.jpg')
        cv2.imwrite(bottom_path, bottom_sheet)
        sheets.append(bottom_path)
        
        return sheets
    
    def detect_answer_regions(self, image_path):
        """
        Detect answer regions in the exam sheet
        """
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Use edge detection to find answer boxes
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        answer_regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            # Filter based on size (adjust based on your exam format)
            if w > 100 and h > 50:  # Minimum size for answer region
                answer_regions.append({
                    'position': (x, y, w, h),
                    'image': img[y:y+h, x:x+w]
                })
        
        return answer_regions