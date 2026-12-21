# License Plate Recognition using OpenCV and Python

## Project overview
This educational computer-vision project finds a likely rectangular vehicle number-plate region in an image and uses Tesseract OCR to read the characters. It can process a saved image or a webcam frame.

**Note:** This is a learning/demo project, not a production ANPR system. Results depend on image quality, angle, lighting, plate style and OCR installation. It may fail to detect or correctly read some plates.

## Features
- Load a vehicle image
- Detect a rectangular plate candidate using OpenCV edge detection and contours
- Preprocess the cropped plate using grayscale, resizing, bilateral filtering and thresholding
- Read alphanumeric characters using Tesseract OCR
- Draw a bounding box and save the annotated result
- Optional webcam mode

## Folder structure
```text
License-Plate-Recognition/
├── src/
│   └── main.py
├── sample_images/
│   └── Add your own vehicle image here
├── output/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Install Tesseract OCR for Windows. After installation, if Python cannot find it, add this line near the imports in `src/main.py` and update the path to match your installation:
   ```python
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```
3. Open PowerShell in the project folder.
4. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
5. Install Python packages:
   ```powershell
   pip install -r requirements.txt
   ```

## Run with an image
Place a clear vehicle image inside `sample_images` (for example, `car.jpg`), then run:
```powershell
python src/main.py --image sample_images/car.jpg
```
The annotated image is saved as `output/result.jpg`.

## Run with webcam
```powershell
python src/main.py --camera
```
Press **S** to process the current frame and **Q** to quit.

## How it works
1. OpenCV converts the image to grayscale and reduces noise.
2. Canny edge detection finds strong edges.
3. Contours are checked for four-sided shapes with a plate-like aspect ratio.
4. The selected region is cropped and enlarged.
5. Tesseract OCR attempts to read uppercase letters and digits.
6. The detected text and bounding box are displayed and the result image is saved.

## Limitations and future improvements
- Contour-based detection can select a non-plate rectangle or miss a plate.
- OCR can misread characters when the plate is blurry, tilted, dirty or poorly lit.
- A future version could use a trained object-detection model, perspective correction, multiple candidate scoring and validation against regional plate formats.

## Responsible use
Use only images and camera feeds you are authorized to process. Avoid collecting or sharing vehicle registration information unnecessarily.
