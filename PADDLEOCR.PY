# from paddleocr import PaddleOCR

# # Initialize OCR engine (disable doc-level classifiers for simple text images)



# # ocr = PaddleOCR(use_doc_orientation_classify=False,
# #                 use_doc_unwarping=False,
# #                 use_textline_orientation=False)



# ocr = PaddleOCR(
#     lang='en',
#     use_angle_cls=False,
#     det_db_box_thresh=0.3,    # lower threshold
#     det_db_unclip_ratio=1.6   # adjust expansion
# )





# # Run OCR on an image (path or URL)
# results = ocr.predict("img.png")
# for line in results:
#     line.print()  # print recognized text and coordinates









#***********************

from paddleocr import PaddleOCR
import cv2

from matplotlib import pyplot as plt

ocr = PaddleOCR(use_angle_cls=True, lang='en')  # need to run only once to download and load model into memory
image_path = r"img.png"
img = cv2.imread(image_path)

plt.figure()
plt.imshow(img)
plt.show()
result = ocr.ocr(image_path, cls=True)
print(result[0][1][1])