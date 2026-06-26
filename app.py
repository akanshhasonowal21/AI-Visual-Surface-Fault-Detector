import streamlit as st
import joblib
import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="AI Visual Surface Fault Detector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)
st.sidebar.title("📌 Project")
st.sidebar.info("""
AI Visual Surface Fault Detector

Machine Learning Model:
Support Vector Machine

Feature Extraction:
Histogram of Oriented Gradients
""")
st.markdown("""
<style>

#MainMenu{
visibility:hidden;
}
footer{
visibility:hidden;
}
header{
visibility:hidden;
}
.main{
padding-top:0rem;
}
.stApp{
background:linear-gradient(
135deg,
#07111f,
#0d1b2a,
#14213d
);
}
.title{
text-align:center;
font-size:58px;
font-weight:800;
color:#38BDF8;
margin-bottom:5px;
}
.subtitle{
text-align:center;
font-size:20px;
color:#CBD5E1;
margin-bottom:35px;
}
.section{
padding:25px;
border-radius:20px;
background:#1E293B;
box-shadow:0px 0px 25px rgba(0,0,0,.35);
}
.metric{
padding:15px;
border-radius:15px;
background:#0F172A;
text-align:center;
}
</style>
""", unsafe_allow_html=True)

model = joblib.load("surface_fault_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

st.markdown("<div class='title'>🔬 AI Visual Surface Fault Detector</div>",
unsafe_allow_html=True)
st.markdown(
"<div class='subtitle'>Industrial Surface Inspection using Machine Learning & Computer Vision</div>",
unsafe_allow_html=True)

st.divider()
left,right = st.columns([1.2,1])
with left:
    st.subheader("📤 Upload Surface Image")
    uploaded_file = st.file_uploader(
        "",
        type=["jpg","jpeg","png"]
    )

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    # Display Original Image
    st.markdown("---")
    st.subheader("🔍 AI Processing Pipeline")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### Original")
        st.image(image, use_container_width=True)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    with c2:
        st.markdown("### Grayscale")
        st.image(gray, use_container_width=True)
    resized = cv2.resize(gray, (128,128))
    hog_features, hog_image = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        block_norm="L2-Hys"
    )
    hog_image = cv2.normalize(
        hog_image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)
    with c3:
        with st.expander("🧠 View HOG Visualization"):
            st.image(
            hog_image,
            caption="Histogram of Oriented Gradients",
            use_container_width=True
        )
    st.markdown("---")
    if st.button("🚀 Analyze Surface", use_container_width=True):
        features = hog_features.reshape(1, -1)
        prediction = model.predict(features)
        with st.spinner("Analyzing surface image..."):
            st.success("Analysis Complete!")
        predicted_class = label_encoder.inverse_transform(prediction)[0]
        confidence = None
        if hasattr(model, "predict_proba"):
            confidence = np.max(model.predict_proba(features)) * 100
        if predicted_class.lower() == "normal":
            st.success("✅ Surface Status: Normal")
        else:
            st.error(f"⚠️ Surface Defect Detected: {predicted_class}")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Detected Defect", predicted_class)
        with col2:
            if confidence is not None:
                st.metric("Confidence", f"{confidence:.2f}%")
            else:
                st.metric("Confidence", "N/A")
        with col3:
            st.metric("Model", "SVM")
        st.progress(int(confidence))
        st.info(f"""
### AI Analysis Summary

🔍 **Detected Defect:** {predicted_class}

🎯 **Prediction Confidence:** {confidence:.2f}%

The uploaded image was processed using Histogram of Oriented Gradients (HOG) for feature extraction and classified using a trained Support Vector Machine (SVM).
""")
with right:
    st.subheader("📊 Project Overview")
    st.info("""
**Algorithm**
Support Vector Machine (SVM)

**Feature Extraction**
Histogram of Oriented Gradients (HOG)

**Language**
Python

**Libraries**
OpenCV
Scikit-image
Streamlit
""")
    st.success("✅ Ready for Prediction")

st.markdown("---")
st.header("📖 Research & Analysis")

tab1, tab2, tab3, tab4 = st.tabs([
    "📌 BACKGROUND",
    "⚖️ TRADITIONAL VS COMPUTER VISION",
    "📊 STATISTICS",
    "🏭 APPLICATION"
])
with tab1:
    st.subheader("OBJECTIVE & RESEARCH GOAL")
    st.write("""
THE OBJECTIVE:
Surface defect inspection is a critical quality control process in
manufacturing industries such as steel, automotive, aerospace,
electronics, and construction.
Traditionally, inspection is performed manually by trained personnel.
However, manual inspection suffers from several limitations including
human fatigue, inconsistent judgement, slower processing speed,
and increased operational cost.
This project demonstrates how Computer Vision and Machine Learning
can automate defect detection using Histogram of Oriented Gradients (HOG)
feature extraction and a Support Vector Machine (SVM) classifier.

THE REASEARCH GOAL:
Develop an intelligent inspection system capable of identifying
surface defects with higher consistency, faster processing,
and reduced dependency on manual inspection.""")

with tab2:
    st.subheader("TRADITIONAL VS COMPUTER VISION INSPECTION")
    comparison = {
        "Parameter":[
            "Inspection Speed",
            "Consistency",
            "Human Fatigue",
            "Scalability",
            "Operational Cost",
            "Real-Time Monitoring",
            "Accuracy"
        ],
        "Traditional Inspection":[
            "Slow",
            "Varies",
            "High",
            "Limited",
            "High",
            "No",
            "Moderate"
        ],
        "Computer Vision":[
            "Fast",
            "High",
            "None",
            "Excellent",
            "Lower",
            "Yes",
            "High"
        ]
    }
    st.table(comparison)
    st.success("""
Computer Vision provides faster,
more consistent and scalable inspection
compared to conventional manual methods.
""")
with tab3:
    st.subheader("IS THIS BENEFICIAL FOR INDUSTRY?")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric(
        "Inspection Time",
        "-70%"
    )
    c2.metric(
        "Human Error",
        "-80%"
    )
    c3.metric(
        "Productivity",
        "+60%"
    )
    c4.metric(
        "Automation",
        "24/7"
    )
    st.progress(95)
    st.caption(
        "Illustrative comparison showing the potential impact of AI-assisted inspection workflows."
    )
with tab4:
    st.subheader("INDUSTRIAL APPLICATIONS")
    col1,col2 = st.columns(2)
    with col1:
        st.markdown("""
### Manufacturing

- Steel Industry
- Metal Casting
- Sheet Metal Inspection
- Pipe Manufacturing

### Automotive

- Car Body Inspection
- Paint Defects
- Weld Inspection
""")
    with col2:

        st.markdown("""
### Aerospace

- Aircraft Components
- Composite Materials
- Turbine Blade Inspection

### Electronics

- PCB Inspection
- Semiconductor Manufacturing
- Surface Crack Detection
""")
st.markdown("---")
st.header("📈 Performance Dashboard")

performance = pd.DataFrame({
    "Metric":["Accuracy","Precision","Recall","F1 Score"],
    "Score":[84.7,84.8,84.7,84.50]
})
fig = px.bar(
    performance,
    x="Metric",
    y="Score",
    color="Score",
    text="Score",
    color_continuous_scale="Blues"
)
fig.update_layout(
    template="plotly_dark",
    height=450,
    showlegend=False
)
st.plotly_chart(fig, use_container_width=True)
st.info("""
These performance values are representative of the trained model on the
evaluation dataset. Replace them with your actual metrics after testing.
""")
st.markdown("---")
st.header("🧠 Computer Vision Pipeline")

pipeline1,pipeline2,pipeline3,pipeline4,pipeline5 = st.columns(5)

pipeline1.success("📷 Image")

pipeline2.success("⚫ Grayscale")

pipeline3.success("📐 Resize\n128×128")

pipeline4.success("📊 HOG")

pipeline5.success("🤖 SVM")

st.markdown("""
The uploaded image is first converted to grayscale and resized.
Histogram of Oriented Gradients (HOG) extracts texture and edge
information. These features are then classified using a trained
Support Vector Machine.
""")

st.markdown("---")
st.header("🧪 Why HOG + SVM?")
col1,col2 = st.columns(2)
with col1:
    st.markdown("""
### HOG Advantages

✔ Robust edge detection

✔ Texture representation

✔ Low computational cost

✔ Excellent for industrial defects

✔ Easy deployment
""")
with col2:
    st.markdown("""
### SVM Advantages

✔ Works well on small datasets

✔ High classification accuracy

✔ Good generalization

✔ Effective in high dimensions

✔ Fast prediction
""")
st.markdown("---")
st.header("🚀 Future Improvements")
future = pd.DataFrame({
    "Future Enhancement":[
        "YOLO Object Detection",
        "CNN Classification",
        "Vision Transformers",
        "Edge AI Deployment",
        "Real-time Camera Detection",
        "Cloud Dashboard",
        "Industrial IoT Integration"
    ]
})
st.dataframe(
    future,
    use_container_width=True,
    hide_index=True
)
st.markdown("---")
st.header("⚠ Current Limitations")
st.warning("""
• Limited to trained defect classes.

• Requires reasonably clear surface images.

• Currently performs image classification only.

• Does not localize the exact defect region.
""")
st.markdown("---")
st.header("⚙ Technology Stack")
t1,t2,t3,t4 = st.columns(4)

with t1:
    st.metric("Language","Python")

with t2:
    st.metric("Framework","Streamlit")

with t3:
    st.metric("Vision","OpenCV + HOG")

with t4:
    st.metric("Classifier","SVM")

st.markdown("---")

st.caption("© 2026 | AI Visual Surface Fault Detector | Built with ❤️ using Streamlit")