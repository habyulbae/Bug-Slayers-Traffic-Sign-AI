
from pathlib import Path
from io import BytesIO
import hashlib
import html

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from model_utils import (
    load_checkpoint,
    predict_image,
    get_device
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CSS_FILE = BASE_DIR / "style.css"

DEVICE = get_device()

MODEL_OPTIONS = [
    "CustomCNN",
    "ResNet18",
    "GoogLeNet"
]

st.set_page_config(
    page_title="Bug Slayers | Traffic Sign AI",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 2. CSS AND HTML FUNCTIONS
# =====================================================

def load_css():
    """Load the external CSS file."""

    if CSS_FILE.exists():
        css = CSS_FILE.read_text(encoding="utf-8")

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )
    else:
        st.warning(
            "style.css was not found. "
            "Please check that it is in the project folder."
        )


def render_html(content):
    """Render custom HTML."""

    st.html(content)


load_css()


# =====================================================
# 3. MODEL LOADING
# =====================================================

@st.cache_resource(show_spinner=False)
def get_model(model_name):
    """Load and cache the selected trained model."""

    model_path = MODEL_DIR / f"{model_name}_best.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path.name}"
        )

    model = load_checkpoint(
        model_name,
        MODEL_DIR,
        DEVICE
    )

    return model


# =====================================================
# 4. SESSION STATE
# =====================================================

DEFAULT_STATE = {
    "page": "Home",
    "last_result": None,
    "last_image_hash": None,
    "last_model": None
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 5. NAVIGATION
# =====================================================

def change_page(page):
    st.session_state.page = page


# =====================================================
# 6. HEADER
# =====================================================

header_left, header_right = st.columns(
    [1.1, 2.9],
    vertical_alignment="center"
)

with header_left:

    render_html("""
    <div class="brand">
        <div class="brand-name">BUG SLAYERS</div>
        <div class="brand-caption">
            TRAFFIC SIGN AI PROJECT
        </div>
    </div>
    """)


with header_right:

    nav1, nav2, nav3 = st.columns(
        [1, 1.5, 1]
    )

    with nav1:

        if st.button(
            "Home",
            key="nav_home",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.page == "Home"
                else "secondary"
            )
        ):
            change_page("Home")
            st.rerun()

    with nav2:

        if st.button(
            "Classification",
            key="nav_classification",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.page == "Classification"
                else "secondary"
            )
        ):
            change_page("Classification")
            st.rerun()

    with nav3:

        if st.button(
            "About",
            key="nav_about",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.page == "About"
                else "secondary"
            )
        ):
            change_page("About")
            st.rerun()


render_html('<div class="header-divider"></div>')


# =====================================================
# 7. HOME PAGE
# =====================================================

if st.session_state.page == "Home":

    # HERO SECTION

    render_html("""
    <div class="hero">

        <div class="hero-content">

            <div class="eyebrow">
                INTELLIGENT TRAFFIC SIGN RECOGNITION
            </div>

            <h1>
                Understand the Road.<br>
                <span>Recognize Every Sign.</span>
            </h1>

            <p>
                An AI-powered image classification project that uses
                deep learning to recognize traffic signs from uploaded images.
            </p>

            <div class="hero-tags">
                <span>Image Recognition</span>
                <span>Deep Learning</span>
                <span>43 Classes</span>
            </div>

        </div>

        <div class="hero-art">

            <div class="orbit orbit-a"></div>
            <div class="orbit orbit-b"></div>

            <div class="hero-card">

                <div class="hero-card-top">
                    AI POWERED
                </div>

                <div class="hero-card-title">
                    Traffic Sign<br>Recognition
                </div>

                <div class="hero-card-bottom">
                    SMART CLASSIFICATION SYSTEM
                </div>

            </div>

        </div>

    </div>
    """)

    # PROJECT OVERVIEW

    render_html("""
    <div class="section-heading">
        <div class="eyebrow">PROJECT OVERVIEW</div>
        <h2>Explore Our Project</h2>
        <p>
            Discover how deep learning can be applied to traffic sign recognition.
        </p>
    </div>
    """)

    card1, card2, card3 = st.columns(
        3,
        gap="large"
    )

    with card1:

        render_html("""
        <div class="feature-card lavender">
            <div class="feature-number">01</div>
            <h3>Image Recognition</h3>
            <p>
                Upload a traffic sign image and preview it before classification.
            </p>
        </div>
        """)

    with card2:

        render_html("""
        <div class="feature-card yellow">
            <div class="feature-number">02</div>
            <h3>Deep Learning</h3>
            <p>
                Explore three trained models for traffic sign recognition.
            </p>
        </div>
        """)

    with card3:

        render_html("""
        <div class="feature-card pink">
            <div class="feature-number">03</div>
            <h3>Classification</h3>
            <p>
                View predicted categories, confidence scores and top predictions.
            </p>
        </div>
        """)

    # HOW IT WORKS

    render_html("""
    <div class="process-section">

        <div class="eyebrow">HOW IT WORKS</div>
        <h2>Three Simple Steps</h2>

        <div class="process-grid">

            <div class="process-item">
                <span>01</span>
                <h3>Select a Model</h3>
                <p>Choose one of the available trained models.</p>
            </div>

            <div class="process-item">
                <span>02</span>
                <h3>Upload an Image</h3>
                <p>Select a traffic sign image from your device.</p>
            </div>

            <div class="process-item">
                <span>03</span>
                <h3>View the Result</h3>
                <p>Run classification and review the predictions.</p>
            </div>

        </div>

    </div>
    """)

    # START BUTTON

    _, button_col, _ = st.columns(
        [1, 1, 1]
    )

    with button_col:

        if st.button(
            "Start Classification",
            type="primary",
            use_container_width=True,
            key="start_classification"
        ):
            change_page("Classification")
            st.rerun()


# =====================================================
# 8. CLASSIFICATION PAGE
# =====================================================

elif st.session_state.page == "Classification":

    # PAGE INTRODUCTION

    render_html("""
    <div class="page-banner">
        <div class="eyebrow">AI CLASSIFICATION</div>
        <h1>Traffic Sign Classification</h1>
        <p>
            Choose a trained model, upload an image,
            and identify its traffic sign category.
        </p>
    </div>
    """)

    left_col, right_col = st.columns(
        [1, 1],
        gap="large"
    )

    # -------------------------------------------------
    # LEFT PANEL: MODEL AND IMAGE UPLOAD
    # -------------------------------------------------

    with left_col:

        with st.container(border=True):

            # MODEL SETTINGS

            render_html("""
            <div class="panel-step">01</div>

            <h2 class="panel-title">
                Model Settings
            </h2>

            <p class="panel-description">
                Select one of the three trained models.
            </p>
            """)

            selected_model = st.selectbox(
                "Select Deep Learning Model",
                MODEL_OPTIONS,
                index=1,
                key="selected_model"
            )

            render_html(f"""
            <div class="model-summary">

                <div class="eyebrow">
                    SELECTED MODEL
                </div>

                <div class="model-name">
                    {html.escape(selected_model)}
                </div>

                <p>
                    GTSRB · 43 traffic sign classes
                </p>

            </div>
            """)

            # IMAGE UPLOAD

            render_html("""
            <div class="panel-separator"></div>

            <div class="panel-step">02</div>

            <h2 class="panel-title">
                Upload Image
            </h2>

            <p class="panel-description">
                Choose a clear traffic sign image.
            </p>
            """)

            uploaded_file = st.file_uploader(
                "Choose an image",
                type=[
                    "jpg",
                    "jpeg",
                    "png",
                    "webp"
                ],
                key="traffic_image"
            )

            st.caption(
                "Supported formats: JPG, JPEG, PNG and WEBP."
            )

    # -------------------------------------------------
    # RIGHT PANEL: PREVIEW AND PREDICTION
    # -------------------------------------------------

    with right_col:

        with st.container(border=True):

            render_html("""
            <div class="panel-step">03</div>

            <h2 class="panel-title">
                Image Preview
            </h2>

            <p class="panel-description">
                Your selected image will appear below.
            </p>
            """)

            if uploaded_file is None:

                # EMPTY IMAGE PLACEHOLDER

                render_html("""
                <div class="image-placeholder">

                    <div class="placeholder-symbol">+</div>

                    <h3>No Image Selected</h3>

                    <p>
                        Upload an image to see the preview here.
                    </p>

                </div>
                """)

                # Do not display an old result without an image.
                st.session_state.last_result = None
                st.session_state.last_image_hash = None

            else:

                image_bytes = uploaded_file.getvalue()

                image_hash = hashlib.sha256(
                    image_bytes
                ).hexdigest()

                try:

                    # OPEN AND PREPARE IMAGE

                    image = Image.open(
                        BytesIO(image_bytes)
                    )

                    image = ImageOps.exif_transpose(
                        image
                    ).convert("RGB")

                    # RESET OLD RESULT WHEN IMAGE OR MODEL CHANGES

                    if (
                        st.session_state.last_image_hash != image_hash
                        or st.session_state.last_model != selected_model
                    ):
                        st.session_state.last_result = None

                    st.session_state.last_image_hash = image_hash
                    st.session_state.last_model = selected_model

                    # IMAGE PREVIEW

                    st.image(
                        image,
                        caption="Uploaded Traffic Sign",
                        width=280
                    )

                    render_html("""
                    <div class="panel-separator"></div>

                    <div class="panel-step">04</div>

                    <h2 class="panel-title">
                        Classification Result
                    </h2>
                    """)

                    # CLASSIFICATION BUTTON

                    if st.button(
                        "Classify Image",
                        type="primary",
                        use_container_width=True,
                        key="classify_button"
                    ):

                        try:

                            with st.spinner(
                                "Analyzing image..."
                            ):

                                model = get_model(
                                    selected_model
                                )

                                predictions = predict_image(
                                    model,
                                    image,
                                    DEVICE,
                                    top_k=3
                                )

                            if not predictions:
                                raise ValueError(
                                    "The model did not return any predictions."
                                )

                            st.session_state.last_result = predictions

                        except Exception as error:

                            st.session_state.last_result = None

                            st.error(
                                f"Classification failed: {error}"
                            )

                    # DISPLAY PREDICTIONS

                    predictions = st.session_state.last_result

                    if predictions:

                        best = predictions[0]

                        class_name = html.escape(
                            str(best["class_name"])
                        )

                        class_id = int(
                            best["class_id"]
                        )

                        confidence = float(
                            best["confidence"]
                        )

                        # MAIN PREDICTION CARD

                        render_html(f"""
                        <div class="prediction-card">

                            <div class="eyebrow">
                                PREDICTED TRAFFIC SIGN
                            </div>

                            <h2>
                                {class_name}
                            </h2>

                            <p>
                                Class ID: {class_id}
                            </p>

                        </div>
                        """)

                        # CONFIDENCE

                        st.metric(
                            "Prediction Confidence",
                            f"{confidence * 100:.2f}%"
                        )

                        st.progress(
                            min(
                                max(confidence, 0.0),
                                1.0
                            )
                        )

                        # TOP 3 PREDICTIONS

                        with st.expander(
                            "View Top 3 Predictions"
                        ):

                            for rank, item in enumerate(
                                predictions[:3],
                                start=1
                            ):

                                item_name = str(
                                    item["class_name"]
                                )

                                item_id = int(
                                    item["class_id"]
                                )

                                probability = float(
                                    item["confidence"]
                                )

                                st.write(
                                    f"**{rank}. {item_name}**"
                                )

                                st.progress(
                                    min(
                                        max(probability, 0.0),
                                        1.0
                                    )
                                )

                                st.caption(
                                    f"Class ID: {item_id} · "
                                    f"{probability * 100:.2f}%"
                                )

                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError
                ) as error:

                    st.session_state.last_result = None

                    st.error(
                        f"Unable to process this image: {error}"
                    )


# =====================================================
# 9. ABOUT PAGE
# =====================================================

elif st.session_state.page == "About":

    # PAGE INTRODUCTION

    render_html("""
    <div class="page-banner">

        <div class="eyebrow">
            ABOUT THE PROJECT
        </div>

        <h1>
            Behind Traffic Sign AI
        </h1>

        <p>
            Exploring image recognition through deep learning technology.
        </p>

    </div>
    """)

    # PROJECT INTRODUCTION

    render_html("""
    <div class="about-card">

        <div class="eyebrow">
            PROJECT INTRODUCTION
        </div>

        <h2>
            What is Traffic Sign AI?
        </h2>

        <p>
            Traffic Sign AI is an image classification application designed
            to recognize traffic sign categories from uploaded images.
            The project uses the German Traffic Sign Recognition Benchmark
            dataset, which contains 43 traffic sign classes.
        </p>

        <p>
            The application includes three trained deep learning models:
            CustomCNN, ResNet18 and GoogLeNet.
        </p>

    </div>
    """)

    # TECHNOLOGY STACK

    render_html("""
    <div class="section-heading">

        <div class="eyebrow">
            TECHNOLOGY STACK
        </div>

        <h2>
            Tools and Technologies
        </h2>

    </div>
    """)

    tech1, tech2, tech3 = st.columns(
        3,
        gap="large"
    )

    with tech1:

        render_html("""
        <div class="feature-card lavender">

            <div class="feature-number">01</div>

            <h3>Python</h3>

            <p>
                Core programming language.
            </p>

        </div>
        """)

    with tech2:

        render_html("""
        <div class="feature-card yellow">

            <div class="feature-number">02</div>

            <h3>PyTorch</h3>

            <p>
                Deep learning framework.
            </p>

        </div>
        """)

    with tech3:

        render_html("""
        <div class="feature-card pink">

            <div class="feature-number">03</div>

            <h3>Streamlit</h3>

            <p>
                Interactive web application framework.
            </p>

        </div>
        """)

    # TEAM INFORMATION

    render_html("""
    <div class="team-card">

        <div class="eyebrow">
            OUR TEAM
        </div>

        <h2>
            BUG SLAYERS
        </h2>

        <p>
            Traffic Sign AI Project
        </p>

    </div>
    """)


# =====================================================
# 10. FOOTER
# =====================================================

render_html("""
<div class="footer">

    <span>
        BUG SLAYERS
    </span>

    <span>
        TRAFFIC SIGN AI PROJECT
    </span>

</div>
""")
