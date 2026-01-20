
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
import numpy as np
import tempfile
import os
import cv2


def initialize_ocr_models(ocr_models, language_code, device):
    ocr_readers = {}

    if "DocTR" in ocr_models:
        ocr_readers["DocTR"] = ocr_predictor(pretrained=True)
    
    return ocr_readers


def perform_ocr(model_name, ocr_readers, image, language_code):
    text = ""
    
    if model_name == "DocTR":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
            image.save(tmp_file, format="PNG")
        file_path = tmp_file.name
        doc = DocumentFile.from_images(file_path)
        result = ocr_readers["DocTR"](doc)
        text = "\n\n".join(
            [
                "\n".join(
                    [
                        " ".join([word.value for word in line.words])
                        for line in block.lines
                    ]
                )
                for block in result.pages[0].blocks
            ]
        )
        os.unlink(file_path)
   
    return text
