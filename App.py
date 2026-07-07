import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
from PIL import Image

st.set_page_config(page_title="AI Segmentation WebApp", layout="wide")

st.title("🤖 Production AI Object Detection & Segmentation Engine")
st.subheader("Hosted Web Application Framework")

# Automatically cache the deep learning model so it loads instantly for web visitors
@st.cache_resource
def load_yolo_model():
    return YOLO('yolov8n-seg.pt')

model = load_yolo_model()

# Configuration Settings Sidebar
st.sidebar.header("⚙️ Model Architecture Parameters")
confidence_threshold = st.sidebar.slider("Confidence Cutoff Threshold", 0.0, 1.0, 0.25, 0.05)

uploaded_file = st.sidebar.file_uploader("Upload Image Asset", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    img_array = np.array(img)
    
    st.subheader(f"📊 Computer Vision Analytics Engine Tracking: {uploaded_file.name}")
    
    # Run absolute real-time inference using the cloud hosted engine
    results = model(img_array, conf=confidence_threshold)
    annotated_frame = results[0].plot()
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Original Input Source Asset", use_container_width=True)
    with col2:
        st.image(annotated_frame, caption="AI Predicted Output Mask Framework", use_container_width=True)
        
    yolo_output_lines = []
    metadata_records = []
    
    if results[0].masks is not None:
        classes = results[0].boxes.cls.cpu().numpy()
        names = model.names
        polygons = results[0].masks.xyn
        
        for idx, (class_id, poly) in enumerate(zip(classes, polygons)):
            class_name = names[int(class_id)]
            coord_str = " ".join([f"{round(pt[0], 6)} {round(pt[1], 6)}" for pt in poly])
            yolo_output_lines.append(f"{int(class_id)} {coord_str}")
            
            for pt_idx, pt in enumerate(poly):
                metadata_records.append({
                    "Instance Name Target": f"{class_name}_{idx + 1}",
                    "Vector Data Checkpoint Node": pt_idx + 1,
                    "Normalized Point X Dimension": round(pt[0], 6),
                    "Normalized Point Y Dimension": round(pt[1], 6)
                })
                
    st.markdown("---")
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.markdown("### 📊 Array Matrix Logs")
        if metadata_records:
            st.dataframe(pd.DataFrame(metadata_records), use_container_width=True)
        else:
            st.info("No explicit object instances extracted inside current bounds configuration.")
    with res_col2:
        st.markdown("### 📄 Computed Datastream Strings")
        yolo_final_text = "\n".join(yolo_lines) if yolo_output_lines else "No target features detected."
        st.code(yolo_final_text, language="text")
      
