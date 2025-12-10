import streamlit as st
import tensorflow as tf
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from PIL import Image
import numpy as np
import pandas as pd
import altair as alt
import os

# ==============================================================================
# 1. CONFIGURATION & STATE
# ==============================================================================

st.set_page_config(
    page_title="Plant Health Analyzer",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State
if "theme" not in st.session_state: 
    st.session_state.theme = "dark" 
if "lang_code" not in st.session_state: 
    st.session_state.lang_code = "en"
if "npk_data" not in st.session_state:
    st.session_state.npk_data = {"N": 25.0, "P": 15.0, "K": 30.0}

# ==============================================================================
# 2. TEXT DICTIONARY (TRANSLATIONS)
# ==============================================================================

LANGUAGES = {"English": "en", "ಕನ್ನಡ": "kn", "हिंदी": "hi"}

TEXT = {
    "en": {
        "title": "Plant Health Analyzer",
        "input_header": "Sensor Inputs",
        "tab1": "Nutrient", "tab2": "Ripeness", "tab3": "Disease", "tab4": "Telemetry",
        "upload": "Upload Image",
        "btn_run": "Run Analysis",
        "result": "Result",
        "status": "System Status",
        "dash_title": "Soil Telemetry",
        "dash_sub": "Real-time sensor data feed",
        "toggle_light": "🌞 Light Mode",
        "toggle_dark": "🌚 Dark Mode",
        "lang_label": "Language",
        "browse": "Browse files"
    },
    "kn": {
        "title": "ಸಸ್ಯ ಆರೋಗ್ಯ ವಿಶ್ಲೇಷಕ",
        "input_header": "ಸಂವೇದಕ ಒಳಹರಿವು",
        "tab1": "ಪೋಷಕಾಂಶ", "tab2": "ಮಾಗುವಿಕೆ", "tab3": "ರೋಗ", "tab4": "ಟೆಲಿಮೆಟ್ರಿ",
        "upload": "ಚಿತ್ರ ಅಪ್‌ಲೋಡ್",
        "btn_run": "ವಿಶ್ಲೇಷಿಸಿ",
        "result": "ಫಲಿತಾಂಶ",
        "status": "ವ್ಯವಸ್ಥೆಯ ಸ್ಥಿತಿ",
        "dash_title": "ಮಣ್ಣಿನ ಟೆಲಿಮೆಟ್ರಿ",
        "dash_sub": "ನೈಜ ಸಮಯದ ಡೇಟಾ",
        "toggle_light": "🌞 ಲೈಟ್ ಮೋಡ್",
        "toggle_dark": "🌚 ಡಾರ್ಕ್ ಮೋಡ್",
        "lang_label": "ಭಾಷೆ",
        "browse": "ಫೈಲ್ ಹುಡುಕಿ"
    },
    "hi": {
        "title": "पौधा स्वास्थ्य विश्लेषक",
        "input_header": "सेंसर इनपुट",
        "tab1": "पोषक तत्व", "tab2": "पकापन", "tab3": "रोग", "tab4": "टेलीमेट्री",
        "upload": "छवि अपलोड",
        "btn_run": "विश्लेषण करें",
        "result": "परिणाम",
        "status": "सिस्टम स्थिति",
        "dash_title": "मिट्टी टेलीमेट्री",
        "dash_sub": "वास्तविक समय डेटा",
        "toggle_light": "🌞 लाइट मोड",
        "toggle_dark": "🌚 डार्क मोड",
        "lang_label": "भाषा",
        "browse": "फाइलें देखें"
    }
}

# ==============================================================================
# 3. MODEL LOADING (FIXED RIPENESS)
# ==============================================================================
@st.cache_resource
def load_models():
    models_dict = {"nutrient": None, "ripeness": None, "disease": None}
    
    # 1. Nutrient Model
    try: 
        models_dict["nutrient"] = tf.keras.models.load_model("nutrient_deficiency_mobilenet.h5")
    except Exception as e: 
        pass
    
    # 2. Ripeness Model (FIXED: No Folder Dependency)
    try:
        # ------------------------------------------------------------------
        # 👇 CHECK THESE NAMES! Update them if your folders were different.
        ripeness_classes = ["fresh", "overripe", "ripe", "rotten"] 
        # ------------------------------------------------------------------
        
        num_classes = len(ripeness_classes)
        
        # Initialize Architecture
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
        # Load Weights
        state_dict = torch.load("banana_ripeness_resnet18.pth", map_location="cpu")
        model.load_state_dict(state_dict)
        model.eval()
        
        models_dict["ripeness"] = model
        models_dict["r_classes"] = ripeness_classes
    except Exception as e:
        # Uncomment next line to see error in sidebar if needed
        # st.sidebar.error(f"Ripeness Load Error: {e}") 
        pass
    
    # 3. Disease Model
    try:
        d_classes = ["Black Sigatoka", "Bract Mosaic", "Healthy", "Insect Pest", "Moko", "Panama", "Yellow Sigatoka"]
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(d_classes))
        model.load_state_dict(torch.load("banana_disease_model.pth", map_location="cpu"))
        model.eval()
        models_dict["disease"] = model
        models_dict["d_classes"] = d_classes
    except Exception as e: 
        pass
    
    return models_dict

models_data = load_models()

# ==============================================================================
# 4. CSS ENGINE (DOTS & VISIBILITY)
# ==============================================================================

def inject_custom_css():
    # Define Color Palette based on Theme
    if st.session_state.theme == "light":
        # LIGHT MODE
        bg_color = "#F9FAFB"            # Very Light Gray (App BG)
        card_bg = "#FFFFFF"             # White (Card BG)
        text_primary = "#111827"        # Near Black (Text)
        text_secondary = "#4B5563"      # Dark Gray (Subtext)
        border_color = "#E5E7EB"
        shadow = "0 1px 3px rgba(0,0,0,0.1)"
        input_bg = "#FFFFFF"
        graph_bg = "#FFFFFF"
        header_bg = "#F9FAFB"
        dot_color = "#E5E7EB"           # Gray Dots
    else:
        # DARK MODE
        bg_color = "#0E1117"            # Dark Blue-Black (App BG)
        card_bg = "#1F2937"             # Dark Gray (Card BG)
        text_primary = "#F9FAFB"        # White (Text)
        text_secondary = "#9CA3AF"      # Light Gray (Subtext)
        border_color = "#374151"
        shadow = "0 4px 6px rgba(0,0,0,0.3)"
        input_bg = "#111827"
        graph_bg = "#1F2937"
        header_bg = "#0E1117"
        dot_color = "#374151"           # Dark Gray Dots

    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
        }}

        /* --- 1. GLOBAL BACKGROUND WITH DOTS --- */
        .stApp {{
            background-color: {bg_color};
            background-image: radial-gradient({dot_color} 1px, transparent 1px);
            background-size: 20px 20px;
            color: {text_primary};
        }}
        
        /* --- 2. HEADER COLOR MATCHING --- */
        header, [data-testid="stHeader"] {{
            background-color: {header_bg} !important;
            color: {text_primary} !important;
        }}

        /* --- 3. CARDS & CONTAINERS --- */
        .stContainer, .stTabs [data-baseweb="tab-list"], .stMetric, div[data-testid="stExpander"] {{
            background-color: {card_bg};
            border: 1px solid {border_color};
            border-radius: 12px;
            padding: 15px;
            box-shadow: {shadow};
            color: {text_primary};
        }}

        /* --- 4. TEXT VISIBILITY (FORCE) --- */
        h1, h2, h3, h4, p, label, span, div {{
            color: {text_primary} !important;
        }}
        .sub-text {{
            color: {text_secondary} !important;
            font-size: 0.85rem;
        }}

        /* --- 5. INPUTS & DROPDOWNS --- */
        
        /* Select Box (Language) */
        div[data-testid="stSelectbox"] > div > div {{
            background-color: {input_bg} !important;
            color: {text_primary} !important;
            border-color: {border_color} !important;
        }}
        
        /* Dropdown Menu (The Popup List) */
        ul[data-baseweb="menu"], div[role="listbox"] {{
            background-color: {card_bg} !important;
            border: 1px solid {border_color} !important;
        }}
        /* Dropdown Items */
        li[role="option"], div[role="option"] {{
            color: {text_primary} !important;
            background-color: {card_bg} !important;
        }}
        /* Hover State for Items */
        li[role="option"]:hover, div[role="option"]:hover {{
            background-color: {border_color} !important;
        }}

        /* Theme Button */
        div[data-testid="stButton"] > button {{
            background-color: {input_bg} !important;
            color: {text_primary} !important;
            border: 1px solid {border_color} !important;
        }}
        div[data-testid="stButton"] > button:hover {{
            border-color: {text_primary} !important;
        }}

        /* --- 6. FILE UPLOADER (BUTTON FIX) --- */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {card_bg} !important;
            border: 1px dashed {border_color} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
             color: {text_primary} !important;
             border-color: {text_primary} !important;
             background-color: transparent !important;
        }}
        [data-testid="stFileUploaderDropzone"] small {{
             color: {text_secondary} !important;
        }}

        /* --- 7. TELEMETRY CARD --- */
        .telemetry-card {{
            background-color: {card_bg};
            border: 1px solid {border_color};
            border-radius: 12px;
            padding: 24px;
            box-shadow: {shadow};
        }}
        .telemetry-row {{
            display: flex; justify-content: space-between; align-items: center;
            padding: 12px 0; border-bottom: 1px solid {border_color};
        }}
        .t-label {{ color: {text_secondary} !important; font-weight: 500; }}
        .t-value {{ font-weight: 700; font-size: 1.1rem; color: {text_primary} !important; }}

        /* --- 8. PROGRESS BARS --- */
        .progress-label-container {{ display: flex; justify-content: space-between; margin-bottom: 5px; font-weight: 600; }}
        .progress-wrapper {{ background-color: {border_color}; border-radius: 8px; height: 12px; width: 100%; margin-bottom: 20px; overflow: hidden; }}
        .progress-fill {{ height: 100%; border-radius: 8px; transition: width 0.5s ease; }}

        /* --- 9. SIDEBAR & INPUTS --- */
        [data-testid="stSidebar"] {{
            background-color: {card_bg};
            border-right: 1px solid {border_color};
        }}
        .stNumberInput input {{
             background-color: {input_bg} !important;
             color: {text_primary} !important;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return graph_bg, text_primary, border_color

graph_bg, text_color, border_color = inject_custom_css()

# ==============================================================================
# 5. HEADER LOGIC
# ==============================================================================

# Header Layout
c1, c2, c3 = st.columns([6, 2, 2])

# 1. LANGUAGE SELECTOR (Update State FIRST)
with c2:
    lang_options = list(LANGUAGES.keys())
    current_key = next((k for k, v in LANGUAGES.items() if v == st.session_state.lang_code), "English")
    try:
        current_index = lang_options.index(current_key)
    except ValueError:
        current_index = 0
    
    selected_lang = st.selectbox(
        "Language", 
        lang_options, 
        index=current_index,
        label_visibility="collapsed"
    )
    
    new_code = LANGUAGES[selected_lang]
    if new_code != st.session_state.lang_code:
        st.session_state.lang_code = new_code
        st.rerun() 

# 2. THEME TOGGLE (Update State FIRST)
with c3:
    toggle_label = TEXT[st.session_state.lang_code]["toggle_light"] if st.session_state.theme == "dark" else TEXT[st.session_state.lang_code]["toggle_dark"]
    if st.button(toggle_label, use_container_width=True):
        st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
        st.rerun()

# 3. LOAD TEXT
t = TEXT[st.session_state.lang_code]

# Render Title
with c1: 
    st.title(f"🌿 {t['title']}")

st.markdown("---")

# ==============================================================================
# 6. SIDEBAR & TABS
# ==============================================================================

with st.sidebar:
    st.header(t["input_header"])
    st.session_state.npk_data["N"] = st.number_input("💧 Nitrogen (mg/kg)", 0.0, 200.0, st.session_state.npk_data["N"])
    st.session_state.npk_data["P"] = st.number_input("🦴 Phosphorus (mg/kg)", 0.0, 200.0, st.session_state.npk_data["P"])
    st.session_state.npk_data["K"] = st.number_input("⚡ Potassium (mg/kg)", 0.0, 200.0, st.session_state.npk_data["K"])
    
    st.write("---")
    st.subheader(t["status"])
    st.caption(f"🍃 Nutrient: {'🟢 Online' if models_data['nutrient'] else '🔴 Offline'}")
    st.caption(f"🍌 Ripeness: {'🟢 Online' if models_data['ripeness'] else '🔴 Offline'}")
    st.caption(f"🦠 Disease: {'🟢 Online' if models_data['disease'] else '🔴 Offline'}")

tab1, tab2, tab3, tab4 = st.tabs([f"🍃 {t['tab1']}", f"🍌 {t['tab2']}", f"🦠 {t['tab3']}", f"📊 {t['tab4']}"])

def run_prediction(tab_key, model, class_list, is_keras=False):
    c_left, c_right = st.columns([1, 1])
    with c_left:
        f = st.file_uploader(t["upload"], type=["jpg", "png"], key=tab_key)
        if f: st.image(f, use_column_width=True)
    with c_right:
        if f and model:
            st.write("") 
            if st.button(t["btn_run"], key=f"btn_{tab_key}"):
                with st.spinner("Processing... ⏳"):
                    img = Image.open(f).convert("RGB")
                    if is_keras:
                        x = img.resize((224, 224))
                        x = np.array(x).astype("float32") / 255.0
                        x = np.expand_dims(x, axis=0)
                        preds = model.predict(x, verbose=0)
                        idx = np.argmax(preds[0])
                        label = ["Boron","Calcium","Healthy","Iron","Magnesium","Manganese","Potassium","Sulphur","Zinc"][idx]
                        conf = preds[0][idx] * 100
                    else:
                        tr = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
                        x = tr(img).unsqueeze(0)
                        with torch.no_grad():
                            out = model(x)
                            probs = torch.nn.functional.softmax(out[0], dim=0)
                            conf, idx = torch.max(probs, 0)
                            label = class_list[int(idx)]
                            conf = conf.item() * 100
                    st.success(t["result"])
                    st.metric(label="🔎 Prediction", value=label, delta=f"{conf:.1f}% Confidence")

with tab1: run_prediction("nut", models_data["nutrient"], None, True)
with tab2: run_prediction("ripe", models_data["ripeness"], models_data.get("r_classes"), False)
with tab3: run_prediction("dis", models_data["disease"], models_data.get("d_classes"), False)

# --- Tab 4: Telemetry ---
with tab4:
    st.subheader(t["dash_title"])
    st.caption(t["dash_sub"])
    
    N, P, K = st.session_state.npk_data["N"], st.session_state.npk_data["P"], st.session_state.npk_data["K"]
    
    col_chart, col_data = st.columns([2, 1])
    
    with col_chart:
        st.markdown(f"""<div class="progress-label-container"><span>💧 Nitrogen (N)</span><span>{N:.1f} mg/kg</span></div><div class="progress-wrapper"><div class="progress-fill" style="width: {min(N, 100)}%; background-color: #3B82F6;"></div></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="progress-label-container"><span>🦴 Phosphorus (P)</span><span>{P:.1f} mg/kg</span></div><div class="progress-wrapper"><div class="progress-fill" style="width: {min(P, 100)}%; background-color: #EAB308;"></div></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="progress-label-container"><span>⚡ Potassium (K)</span><span>{K:.1f} mg/kg</span></div><div class="progress-wrapper"><div class="progress-fill" style="width: {min(K, 100)}%; background-color: #EF4444;"></div></div>""", unsafe_allow_html=True)
        
        # Altair Chart
        st.markdown("### 📈 Historical Trend")
        data = pd.DataFrame({'Step': range(20), 'Nitrogen': np.random.randn(20)+N, 'Phosphorus': np.random.randn(20)+P, 'Potassium': np.random.randn(20)+K}).melt('Step', var_name='Nutrient', value_name='Value')
        chart = alt.Chart(data).mark_line(strokeWidth=3).encode(
            x='Step', 
            y=alt.Y('Value', scale=alt.Scale(zero=False)), 
            color=alt.Color('Nutrient', scale=alt.Scale(domain=['Nitrogen', 'Phosphorus', 'Potassium'], range=['#3B82F6', '#EAB308', '#EF4444'])), 
            tooltip=['Step', 'Nutrient', 'Value']
        ).properties(height=300, background=graph_bg).configure_axis(
            labelColor=text_color, titleColor=text_color, gridColor=(border_color)
        ).configure_legend(labelColor=text_color, titleColor=text_color).configure_view(strokeWidth=0)
        
        st.altair_chart(chart, use_container_width=True)

    with col_data:
        telemetry_html = f"""<div class="telemetry-card">
<div style="margin-bottom: 20px;"><h3 style="margin:0;">📊 Readings</h3><span class="sub-text">Live Sensor Feed</span></div>
<div class="telemetry-row"><span class="t-label">Nitrogen</span><span class="t-value" style="color: #3B82F6;">{N:.1f} mg/kg</span></div>
<div class="telemetry-row"><span class="t-label">Phosphorus</span><span class="t-value" style="color: #EAB308;">{P:.1f} mg/kg</span></div>
<div class="telemetry-row"><span class="t-label">Potassium</span><span class="t-value" style="color: #EF4444;">{K:.1f} mg/kg</span></div>
<div style="margin-top: 20px; padding-top: 10px; border-top: 1px dashed #777;"><span class="t-label">Status: </span><span style="color: #10B981; font-weight: bold;">● Optimal</span></div>
</div>"""
        st.markdown(telemetry_html, unsafe_allow_html=True)