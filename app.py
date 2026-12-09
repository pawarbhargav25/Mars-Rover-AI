
import os
from io import BytesIO

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Mars Rover AI",
    page_icon="🚀",
    layout="wide"
)

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(3, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)
        self.bottleneck = DoubleConv(128, 256)
        self.up4 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec4 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec3 = DoubleConv(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec2 = DoubleConv(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, 2)
        self.dec1 = DoubleConv(32, 16)
        self.out = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "mars_rover_unet.pth")

COLORS = np.array([
    [120, 85, 60],
    [150, 150, 150],
    [220, 190, 120],
    [255, 50, 50]
], dtype=np.uint8)

CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = UNet(num_classes=4)
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


st.title("🚀 Mars Rover AI")
st.subheader("AI-Powered Mars Terrain Segmentation")
st.write(
    "Upload a Mars surface image and analyze its terrain "
    "using a trained U-Net deep learning model."
)

st.divider()

uploaded = st.file_uploader(
    "Upload Mars Surface Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
        original_size = image.size

        resized = image.resize((128, 128), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

        with st.spinner("Analyzing Mars terrain..."):
            model = load_model()

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)
                prediction = output.argmax(dim=1)[0].numpy()
                confidence = probabilities.max(dim=1)[0].mean().item()

        mask = Image.fromarray(prediction.astype(np.uint8))
        mask = mask.resize(original_size, Image.Resampling.NEAREST)
        prediction = np.asarray(mask)

        colored = COLORS[prediction]
        segmented_image = Image.fromarray(colored)
        overlay = Image.blend(image, segmented_image, 0.45)

        st.success("Terrain analysis completed!")

        st.subheader("Image Comparison")
        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Original Mars Image",
                use_container_width=True
            )

        with col2:
            st.image(
                segmented_image,
                caption="Predicted Terrain Segmentation",
                use_container_width=True
            )

        st.subheader("Terrain Class Legend")
        legend_cols = st.columns(4)

        for i, name in enumerate(CLASS_NAMES):
            with legend_cols[i]:
                st.markdown(
                    f"<div style='background:rgb{tuple(COLORS[i])};"
                    f"padding:10px;border-radius:8px;color:black;"
                    f"text-align:center;font-weight:bold'>{i} = {name}</div>",
                    unsafe_allow_html=True
                )

        st.subheader("Terrain Overlay")
        st.image(
            overlay,
            caption="Original + Segmentation Overlay",
            use_container_width=True
        )

        st.subheader("Model Confidence")
        st.metric(
            "Mean Maximum Pixel Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.subheader("Terrain Percentage Distribution")
        cols = st.columns(4)

        for i, name in enumerate(CLASS_NAMES):
            count = int(np.sum(prediction == i))
            percentage = count / prediction.size * 100

            with cols[i]:
                st.metric(name, f"{percentage:.2f}%")
                st.progress(float(percentage / 100))

        st.subheader("Download Results")

        buffer = BytesIO()
        segmented_image.save(buffer, format="PNG")

        st.download_button(
            label="⬇️ Download Predicted Segmentation",
            data=buffer.getvalue(),
            file_name="mars_terrain_segmentation.png",
            mime="image/png",
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

else:
    st.info("Upload a Mars surface image to begin terrain analysis.")

st.divider()
st.caption("Mars Rover AI | U-Net Deep Learning | Terrain Segmentation")
