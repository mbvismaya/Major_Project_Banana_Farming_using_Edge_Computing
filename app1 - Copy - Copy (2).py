import streamlit as st
import tensorflow as tf
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from PIL import Image
import numpy as np

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="🌱 Plant Health Analyzer",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌱 Plant Health Analyzer")
st.markdown("---")

# -------------------- MODEL LOADING --------------------
@st.cache_resource
def load_models():
    models_dict = {}

    # ---------- 1) NUTRIENT MODEL (Keras, 9 classes) ----------
    try:
        nutrient_model = tf.keras.models.load_model(
            "nutrient_deficiency_mobilenet.h5"
        )
        models_dict["nutrient"] = nutrient_model
        st.sidebar.success("✅ Nutrient model loaded")
    except Exception as e:
        st.sidebar.error(
            f"❌ nutrient_deficiency_mobilenet.h5 missing or invalid\n{e}"
        )
        models_dict["nutrient"] = None

    nutrient_classes = [
        "Boron",
        "Calcium",
        "Healthy",
        "Iron",
        "Magnesium",
        "Manganese",
        "Potassium",
        "Sulphur",
        "Zinc",
    ]
    models_dict["nutrient_classes"] = nutrient_classes

    # ---------- 2) RIPENESS MODEL (PyTorch ResNet18) ----------
    try:
        DATA_DIR = r"Banana Ripeness Detection Dataset"
        tmp_ds = datasets.ImageFolder(root=DATA_DIR, transform=transforms.ToTensor())
        ripeness_classes = tmp_ds.classes  # same order as training
        num_classes_ripeness = len(ripeness_classes)

        ripeness_model = models.resnet18(weights=None)
        ripeness_model.fc = nn.Linear(
            ripeness_model.fc.in_features, num_classes_ripeness
        )
        state_dict = torch.load(
            "banana_ripeness_resnet18.pth", map_location="cpu"
        )
        ripeness_model.load_state_dict(state_dict)
        ripeness_model.eval()

        models_dict["ripeness"] = ripeness_model
        models_dict["ripeness_classes"] = ripeness_classes
        st.sidebar.success(
            f"✅ Ripeness model loaded ({num_classes_ripeness} classes)"
        )
    except Exception as e:
        st.sidebar.error(
            f"❌ banana_ripeness_resnet18.pth or dataset missing/invalid\n{e}"
        )
        models_dict["ripeness"] = None
        models_dict["ripeness_classes"] = None

    # ---------- 3) DISEASE MODEL (PyTorch ResNet18, 7 classes) ----------
    disease_classes = [
        "Banana Black Sigatoka Disease",
        "Banana Bract Mosaic Virus Disease",
        "Banana Healthy Leaf",
        "Banana Insect Pest Disease",
        "Banana Moko Disease",
        "Banana Panama Disease",
        "Banana Yellow Sigatoka Disease",
    ]
    models_dict["disease_classes"] = disease_classes

    try:
        disease_model = models.resnet18(weights=None)
        disease_model.fc = nn.Linear(
            disease_model.fc.in_features, len(disease_classes)
        )
        state_dict = torch.load(
            "banana_disease_model.pth", map_location="cpu"
        )
        disease_model.load_state_dict(state_dict)
        disease_model.eval()

        models_dict["disease"] = disease_model
        st.sidebar.success("✅ Disease model loaded (7 classes)")
    except Exception as e:
        st.sidebar.error(
            f"❌ banana_disease_model.pth missing or invalid\n{e}"
        )
        models_dict["disease"] = None

    return models_dict


models_dict = load_models()

# -------------------- PREPROCESSING --------------------
def preprocess_keras(image: Image.Image):
    img = image.resize((224, 224))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def preprocess_pytorch(image: Image.Image):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return transform(image).unsqueeze(0)


# -------------------- NPK SIDEBAR --------------------
if "npk_data" not in st.session_state:
    st.session_state.npk_data = {"N": 25.0, "P": 15.0, "K": 30.0}

with st.sidebar:
    st.header("🌱 NPK Sensor")
    st.session_state.npk_data["N"] = st.number_input(
        "Nitrogen (mg/kg)",
        min_value=0.0,
        max_value=200.0,
        value=st.session_state.npk_data["N"],
        step=0.1,
    )
    st.session_state.npk_data["P"] = st.number_input(
        "Phosphorus (mg/kg)",
        min_value=0.0,
        max_value=200.0,
        value=st.session_state.npk_data["P"],
        step=0.1,
    )
    st.session_state.npk_data["K"] = st.number_input(
        "Potassium (mg/kg)",
        min_value=0.0,
        max_value=200.0,
        value=st.session_state.npk_data["K"],
        step=0.1,
    )
    st.markdown("---")
    st.info("💡 Later: Arduino will auto‑update these values.")

# -------------------- TABS --------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["🌿 Nutrient Deficiency", "🍌 Banana Ripeness", "🦠 Banana Disease", "📊 Dashboard"]
)

# ---------- TAB 1: NUTRIENT DEFICIENCY ----------
with tab1:
    st.header("Detect Nutrient Deficiencies")
    st.write("Upload plant leaf image for analysis.")

    uploaded = st.file_uploader(
        "Choose image...",
        type=["jpg", "jpeg", "png"],
        key="nutrient_upload",
    )

    nutrient_model = models_dict["nutrient"]

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        if nutrient_model is None:
            st.error("Nutrient model is not loaded. Check .h5 file.")
        else:
            if st.button("🔍 Analyze Nutrients", type="primary"):
                with st.spinner("Analyzing..."):
                    x = preprocess_keras(image)
                    preds = nutrient_model.predict(x, verbose=0)
                    idx = int(np.argmax(preds[0]))
                    conf = float(preds[0][idx] * 100)

                    nutrient_classes = models_dict["nutrient_classes"]
                    label = nutrient_classes[idx]

                    st.success(f"Result: {label} ({conf:.1f}%)")
                    st.balloons()

# ---------- TAB 2: BANANA RIPENESS ----------
with tab2:
    st.header("Banana Ripeness Classification")
    st.write("Upload banana image to check ripeness.")

    uploaded = st.file_uploader(
        "Choose image...",
        type=["jpg", "jpeg", "png"],
        key="ripeness_upload",
    )

    ripeness_model = models_dict["ripeness"]
    ripeness_classes = models_dict["ripeness_classes"]

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        if ripeness_model is None or ripeness_classes is None:
            st.error(
                "Ripeness model or class names not loaded. "
                "Check .pth file and Banana Ripeness Detection Dataset folder."
            )
        else:
            if st.button("🍌 Check Ripeness", type="primary"):
                with st.spinner("Analyzing..."):
                    x = preprocess_pytorch(image)
                    with torch.no_grad():
                        out = ripeness_model(x)
                        probs = torch.nn.functional.softmax(out[0], dim=0)
                        conf, idx = torch.max(probs, 0)

                    label = ripeness_classes[int(idx)]
                    st.success(
                        f"Ripeness: {label} ({conf.item() * 100:.1f}%)"
                    )
                    st.balloons()

# ---------- TAB 3: BANANA DISEASE ----------
with tab3:
    st.header("Banana Disease Detection")
    st.write("Upload banana leaf image for disease detection.")

    uploaded = st.file_uploader(
        "Choose image...",
        type=["jpg", "jpeg", "png"],
        key="disease_upload",
    )

    disease_model = models_dict["disease"]
    disease_classes = models_dict["disease_classes"]

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        if disease_model is None:
            st.error("Disease model is not loaded. Check .pth file.")
        else:
            if st.button("🦠 Detect Disease", type="primary"):
                with st.spinner("Analyzing..."):
                    x = preprocess_pytorch(image)
                    with torch.no_grad():
                        out = disease_model(x)
                        probs = torch.nn.functional.softmax(out[0], dim=0)
                        conf, idx = torch.max(probs, 0)

                    label = disease_classes[int(idx)]
                    st.success(
                        f"Disease: {label} ({conf.item() * 100:.1f}%)"
                    )
                    st.balloons()

# ---------- TAB 4: DASHBOARD ----------
with tab4:
    st.header("📊 Plant Health Dashboard")

    N = st.session_state.npk_data["N"]
    P = st.session_state.npk_data["P"]
    K = st.session_state.npk_data["K"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Nitrogen", f"{N:.1f} mg/kg")
    c2.metric("Phosphorus", f"{P:.1f} mg/kg")
    c3.metric("Potassium", f"{K:.1f} mg/kg")

    st.subheader("Soil Nutrient Balance (rough scale)")
    b1, b2, b3 = st.columns(3)
    b1.progress(min(N / 50.0, 1.0))
    b2.progress(min(P / 40.0, 1.0))
    b3.progress(min(K / 60.0, 1.0))

st.markdown("**Ready!** 3 models in same folder. Run `streamlit run app.py`.")
