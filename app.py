# import streamlit as st
# from PIL import Image
# import fitz  # PyMuPDF
# import numpy as np
# import tempfile
# import os
# import time
# import io
# import json
# import torch
# import cv2

# # Import OCR engines
# import ocr_engines

# # Try importing LLM processor if LLM features are to be used
# llm_available = False
# try:
#     import llm_processor

#     llm_available = True
# except ImportError:
#     pass  # LLM features will be disabled

# # Create results folder if it doesn't exist
# if not os.path.exists("results"):
#     os.makedirs("results")

# # Streamlit application
# st.title("OCRInsight")

# # Sidebar
# st.sidebar.header("Settings")


# # Function to save text to file
# def save_text_to_file(attributes_of_output, all_ocr_text, filename):
#     with open(filename, "a", encoding="utf-8") as f:
#         f.write("\n" + "-" * 75 + "\n")
#         f.write("Attributes of Output:\n")
#         f.write(attributes_of_output)
#         f.write("\nOCR Result:\n")
#         f.write(all_ocr_text)
#         f.write("\n" + "-" * 75 + "\n")
#     st.success(f"{filename} saved successfully!")


# # Device selection
# device = st.sidebar.radio("Select Device", ["CPU", "GPU (CUDA)"])
# save_output = st.sidebar.checkbox("Save Outputs")

# # Language selection
# language = st.sidebar.selectbox(
#     "Select Language", ["Türkçe", "English", "Français", "Deutsch", "Español"]
# )

# # Map selected language to language codes
# language_codes = {
#     "Türkçe": "tr",
#     "English": "en",
#     "Français": "fr",
#     "Deutsch": "de",
#     "Español": "es",
# }

# # OCR model selection
# ocr_models = st.sidebar.multiselect(
#     "Select OCR Models",
#     ["DocTR"]  # default selection
# )

# # LLM model selection
# llm_model = st.sidebar.selectbox(
#     "Select LLM Model", ["Only OCR Mode", "llama3.1", "llama3", "gemma2"]
# )

# # Conditional UI elements based on LLM model selection
# if llm_model != "Only OCR Mode" and llm_available:
#     user_command = st.sidebar.text_input("Enter command:", "")

#     task_type = st.sidebar.radio("Select task type:", ["Summarize", "Generate"])
# elif llm_model != "Only OCR Mode" and not llm_available:
#     st.sidebar.warning(
#         "LLM features are not available. Please install 'ollama' to enable LLM processing."
#     )
#     llm_model = "Only OCR Mode"

# # Check GPU availability
# if device == "GPU (CUDA)" and not torch.cuda.is_available():
#     st.sidebar.warning("GPU (CUDA) not available. Switching to CPU.")
#     device = "CPU"

# # Initialize OCR models
# ocr_readers = ocr_engines.initialize_ocr_models(
#     ocr_models, language_codes[language], device
# )

# # File upload
# uploaded_file = st.file_uploader(
#     "Upload File (PDF, Image)", type=["pdf", "png", "jpg", "jpeg"]
# )

# # Create results folder if it doesn't exist
# if not os.path.exists("results"):
#     os.makedirs("results")

# if uploaded_file is not None:
#     start_time = time.time()

#     if uploaded_file.type == "application/pdf":
#         pdf_document = fitz.open(stream=uploaded_file.read(), filetype="pdf")
#         images = []
#         for page_num in range(len(pdf_document)):
#             page = pdf_document.load_page(page_num)
#             pix = page.get_pixmap()
#             img_data = pix.tobytes("png")
#             img = Image.open(io.BytesIO(img_data))
#             images.append(img)
#         total_pages = len(pdf_document)
#         pdf_document.close()
#     else:
#         images = [Image.open(uploaded_file)]
#         total_pages = 1

#     all_ocr_texts = {
#         model_name: "" for model_name in ocr_models
#     }  # To store OCR text for each model

#     for page_num, image in enumerate(images, start=1):
#         st.image(image, caption=f"Page {page_num}/{total_pages}", use_column_width=True)

#         # Perform OCR with each selected model
#         for model_name in ocr_models:
#             text = ocr_engines.perform_ocr(
#                 model_name, ocr_readers, image, language_codes[language]
#             )
#             all_ocr_texts[
#                 model_name
#             ] += f"--- Page {page_num} ({model_name}) ---\n{text}\n\n"

#             st.subheader(f"OCR Result ({model_name}) - Page {page_num}/{total_pages}:")
#             st.text(text)

#     end_time = time.time()
#     process_time = end_time - start_time

#     st.info(f"Processing time: {process_time:.2f} seconds")

#     # Save OCR outputs if selected
#     if save_output:
#         attributes_of_output = {
#             "Model Names": ocr_models,
#             "Language": language,
#             "Device": device,
#             "Process Time": process_time,
#         }
#         for model_name, ocr_text in all_ocr_texts.items():
#             filename = f"results//ocr_output_{model_name}.txt"
#             save_text_to_file(
#                 json.dumps(attributes_of_output, ensure_ascii=False), ocr_text, filename
#             )

#     # LLM processing
#     if (
#         llm_model != "Only OCR Mode"
#         and llm_available
#         and st.sidebar.button("Start LLM Processing")
#     ):
#         st.subheader("LLM Processing Result:")

#         # Combine all OCR texts
#         combined_ocr_text = "\n".join(all_ocr_texts.values())

#         # Prepare the prompt based on the task type
#         if task_type == "Summarize":
#             prompt = f"Please summarize the following text. Command: {user_command}\n\nText: {combined_ocr_text}"
#         else:  # "Generate"
#             prompt = f"Please generate new text based on the following text. Command: {user_command}\n\nText: {combined_ocr_text}"

#         llm_output = llm_processor.process_with_llm(llm_model, prompt)

#         # Display the result
#         st.write(f"Processing completed using '{llm_model}' model.")
#         st.text_area("LLM Output:", value=llm_output, height=300)

#         # Save LLM output if selected
#         if save_output:
#             filename = "llm_output.txt"
#             save_text_to_file(llm_output, "", filename)

# elif llm_model != "Only OCR Mode" and not llm_available:
#     st.warning(
#         "LLM features are not available. Please install 'ollama' to enable LLM processing."
#     )

# st.sidebar.info(f"Selected device: {device}")









"""
Streamlit dashboard for Roboflow -> YOLOv8 workflow
- Download dataset from Roboflow
- Load / train a YOLOv8 model (Ultralytics)
- Evaluate model and show metrics
- Run inference on uploaded images or dataset test set
- Download results as a ZIP

Usage:
1) Install dependencies (locally or in Colab):
   pip install streamlit roboflow ultralytics pillow matplotlib
2) Run:
   streamlit run YOLOv8_Roboflow_Streamlit_Dashboard.py

Notes:
- Training can be long and resource intensive. Use a machine with GPU if available.
- This is a single-file dashboard intended for local / cloud VM use. If you're running inside Google Colab,
  you can still run Streamlit via `streamlit` or adapt this file into a notebook cell.

"""

import streamlit as st
from pathlib import Path
import tempfile
import os
import zipfile
import io
import time
import shutil
from PIL import Image
import matplotlib.pyplot as plt

# Try imports that may not be installed in user's environment
try:
    from roboflow import Roboflow
except Exception as e:
    Roboflow = None

try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None

st.set_page_config(page_title="YOLOv8 + Roboflow Dashboard", layout="wide")

st.title("YOLOv8 + Roboflow Dashboard")

# ------------------------- Sidebar: credentials + actions -------------------------
st.sidebar.header("Roboflow / Model settings")
api_key = st.sidebar.text_input("Roboflow API Key", value="qRrXg8lddLiyaDI6ua8Z", type="password")
workspace = st.sidebar.text_input("Workspace", value="suman-p1p4g")
project = st.sidebar.text_input("Project", value="my-first-project-prmfb")
version = st.sidebar.number_input("Version", value=3, min_value=1)

model_choice = st.sidebar.selectbox("Pretrained YOLOv8", options=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
epochs = st.sidebar.number_input("Train epochs", value=50, min_value=1)
imgsz = st.sidebar.number_input("Image size", value=640, min_value=64, step=64)
batch_size = st.sidebar.number_input("Batch size", value=16, min_value=1)
experiment_name = st.sidebar.text_input("Experiment name", value="retinopathy-yolov8")

st.sidebar.markdown("---")

if Roboflow is None or YOLO is None:
    st.sidebar.error("Missing packages: install 'roboflow' and 'ultralytics' (and 'streamlit') to use the dashboard.")
    st.sidebar.info("Run: pip install streamlit roboflow ultralytics pillow matplotlib")

# ------------------------- Utility functions -------------------------

def download_dataset(api_key: str, workspace: str, project_name: str, version_number: int) -> str:
    """Download the Roboflow dataset and return dataset.location (path)
    This mirrors the code you provided earlier.
    """
    if Roboflow is None:
        raise RuntimeError("roboflow package is not installed")
    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project_name)
    ver = proj.version(version_number)
    dataset = ver.download("yolov8")
    return dataset.location


def load_yolo_model(model_name: str):
    if YOLO is None:
        raise RuntimeError("ultralytics package is not installed")
    # This will load a local file name such as 'yolov8n.pt' (Ultralytics will fetch it automatically)
    model = YOLO(model_name)
    return model


def zip_dir_bytes(path: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        base_path = Path(path)
        if not base_path.exists():
            return b""
        for file in base_path.rglob('*'):
            arcname = file.relative_to(base_path.parent)
            zf.write(file, arcname)
    buf.seek(0)
    return buf.read()


# ------------------------- Main UI -------------------------
col1, col2 = st.columns([1, 2])

with col1:
    st.header("Dataset")
    if st.button("Download dataset from Roboflow"):
        try:
            with st.spinner("Downloading dataset from Roboflow..."):
                dataset_location = download_dataset(api_key, workspace, project, version)
                st.success(f"Dataset downloaded: {dataset_location}")
                st.session_state["dataset_location"] = dataset_location
        except Exception as e:
            st.error(f"Failed to download dataset: {e}")

    if "dataset_location" in st.session_state:
        st.write("Dataset location:")
        st.code(st.session_state["dataset_location"])
        # list a few example images
        try:
            test_images_dir = Path(st.session_state["dataset_location"]) / "test" / "images"
            sample_images = list(test_images_dir.glob("**/*.*"))[:6]
            if sample_images:
                st.write("Sample test images:")
                for p in sample_images:
                    st.image(str(p), width=120, caption=p.name)
        except Exception:
            pass

    st.markdown("---")
    st.header("Model")
    if st.button("Load YOLOv8 model"):
        try:
            with st.spinner("Loading model..."):
                model = load_yolo_model(model_choice)
                st.session_state["model"] = model
                st.success(f"Loaded {model_choice}")
        except Exception as e:
            st.error(f"Failed to load model: {e}")

    if "model" in st.session_state:
        st.write("Model loaded: ")
        st.text(str(st.session_state["model"]))

    st.markdown("---")
    st.header("Train / Eval")
    if st.button("Start training"):
        if "dataset_location" not in st.session_state:
            st.error("Download dataset first")
        elif "model" not in st.session_state:
            st.error("Load a model first")
        else:
            model = st.session_state["model"]
            data_yaml = str(Path(st.session_state["dataset_location"]) / "data.yaml")
            try:
                with st.spinner("Training... (this may take a long time)"):
                    results = model.train(
                        data=data_yaml,
                        epochs=int(epochs),
                        imgsz=int(imgsz),
                        batch=int(batch_size),
                        name=experiment_name
                    )
                st.success("Training finished")
                st.session_state["last_train_result"] = results
                # The ultralytics training returns a results object; attempt to extract metrics if present
                try:
                    # If you're using Ultralytics >=8, results may be a dict-like or object
                    st.write(results)
                except Exception:
                    st.write("Training completed. Check run outputs in runs/train/ or runs/detect/")
            except Exception as e:
                st.error(f"Training failed: {e}")

    if st.button("Run validation (model.val())"):
        if "model" not in st.session_state:
            st.error("Load a model first")
        else:
            model = st.session_state["model"]
            try:
                with st.spinner("Running validation..."):
                    metrics = model.val()
                st.success("Validation completed")
                st.session_state["val_metrics"] = metrics
                st.write(metrics)
            except Exception as e:
                st.error(f"Validation failed: {e}")

    st.markdown("---")
    st.header("Results download")
    if st.button("Zip last detection run"):
        # heuristics: look for runs/detect/<experiment_name>* or runs/train/<experiment_name>*
        candidates = list(Path("runs").glob("**/*"))
        matched = None
        for c in candidates:
            if experiment_name in str(c):
                matched = c
                break
        if matched is None:
            st.error("No run folder found matching the experiment name. Run training or inference first.")
        else:
            bytes_zip = zip_dir_bytes(str(matched))
            if bytes_zip:
                st.download_button("Download ZIP of run", data=bytes_zip, file_name=f"{matched.name}.zip")
            else:
                st.error("Failed to create zip")

with col2:
    st.header("Inference")
    uploaded_files = st.file_uploader("Upload image(s) for detection", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    if st.button("Run inference on uploaded images"):
        if "model" not in st.session_state:
            st.error("Load a model first")
        elif not uploaded_files:
            st.error("Upload at least one image")
        else:
            model = st.session_state["model"]
            tmpdir = tempfile.mkdtemp()
            try:
                input_paths = []
                for f in uploaded_files:
                    p = Path(tmpdir) / f.name
                    p.write_bytes(f.getbuffer())
                    input_paths.append(str(p))

                with st.spinner("Running inference..."):
                    preds = model.predict(source=input_paths, conf=0.25, save=True)

                # display predictions
                st.success("Inference finished")
                # Ultralytics results: preds is a Results object list
                for res in preds:
                    try:
                        img = res.plot()  # numpy array with boxes drawn
                        st.image(img, channels="BGR")
                    except Exception:
                        st.write(res)

                # provide ZIP of runs/detect
                runs_detect = list(Path("runs/detect").glob("*"))
                if runs_detect:
                    latest = sorted(runs_detect, key=os.path.getmtime)[-1]
                    bytes_zip = zip_dir_bytes(str(latest))
                    st.download_button("Download latest detect run", data=bytes_zip, file_name=f"{latest.name}.zip")
            except Exception as e:
                st.error(f"Inference failed: {e}")
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

    st.markdown("---")
    st.header("Quick eval on dataset test images")
    if st.button("Run inference on dataset test set"):
        if "dataset_location" not in st.session_state:
            st.error("Download dataset first")
        elif "model" not in st.session_state:
            st.error("Load a model first")
        else:
            model = st.session_state["model"]
            test_images_dir = Path(st.session_state["dataset_location"]) / "test" / "images"
            if not test_images_dir.exists():
                st.error("Couldn't find test images in dataset (expected test/images)")
            else:
                with st.spinner("Running inference on dataset test images (first 20 images)..."):
                    src = str(test_images_dir)
                    preds = model.predict(source=src, conf=0.25, save=True)
                st.success("Finished inference on test set")
                # show sample outputs
                runs_detect = list(Path("runs/detect").glob("*"))
                if runs_detect:
                    latest = sorted(runs_detect, key=os.path.getmtime)[-1]
                    sample_imgs = list(latest.glob("**/*.jpg"))[:6]
                    for s in sample_imgs:
                        st.image(str(s), caption=s.name)

# ------------------------- Footer: small tips -------------------------

st.markdown("---")
st.subheader("Tips & notes")
st.write(
    """
    - This dashboard provides a simple GUI for the common Roboflow -> YOLOv8 workflow.
    - Training and inference run in the same process as Streamlit; long-running operations will block the UI.
    - For heavy training use a dedicated script or notebook on a GPU VM and use the dashboard to inspect / visualize results.
    - If you want a Colab notebook version (so you can run cells and see outputs inline), tell me and I will create one.
    """
)

# End of file
# 1) Print the class name map the model is using
print("model.names:", model.names)   # ultralytics YOLO model stores names here

# 2) If you did a predict run and have results:
results = model.predict(source="some_image.jpg", conf=0.25)
for res in results:   # res is a Results object
    for box in res.boxes:
        cls_idx = int(box.cls.cpu().numpy())      # class index
        conf = float(box.conf.cpu().numpy())     # confidence
        print(cls_idx, model.names[cls_idx], conf)

