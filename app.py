import streamlit as st
import cv2
import numpy as np
import zigzag as zz
import data_embedding as stego
import image_preparation as img
import bitstring
import struct

NUM_CHANNELS = 3

def encode(image, message):
    raw_cover_image = cv2.imdecode(np.fromstring(image.read(), np.uint8), cv2.IMREAD_COLOR)
    height, width = raw_cover_image.shape[:2]
    while height % 8:
        height += 1
    while width % 8:
        width += 1
    valid_dim = (width, height)
    padded_image = cv2.resize(raw_cover_image, valid_dim)
    cover_image_f32 = np.float32(padded_image)
    cover_image_YCC = img.YCC_Image(cv2.cvtColor(cover_image_f32, cv2.COLOR_BGR2YCrCb))

    stego_image = np.empty_like(cover_image_f32)

    for chan_index in range(NUM_CHANNELS):
        dct_blocks = [cv2.dct(block) for block in cover_image_YCC.channels[chan_index]]
        dct_quants = [np.around(np.divide(item, img.JPEG_STD_LUM_QUANT_TABLE)) for item in dct_blocks]
        sorted_coefficients = [zz.zigzag(block) for block in dct_quants]

        if chan_index == 0:
            secret_data = ""
            for char in message.encode('ascii'):
                secret_data += bitstring.pack('uint:8', char)
            embedded_dct_blocks = stego.embed_encoded_data_into_DCT(secret_data, sorted_coefficients)
            desorted_coefficients = [zz.inverse_zigzag(block, vmax=8, hmax=8) for block in embedded_dct_blocks]
        else:
            desorted_coefficients = [zz.inverse_zigzag(block, vmax=8, hmax=8) for block in sorted_coefficients]

        dct_dequants = [np.multiply(data, img.JPEG_STD_LUM_QUANT_TABLE) for data in desorted_coefficients]
        idct_blocks = [cv2.idct(block) for block in dct_dequants]
        stego_image[:, :, chan_index] = np.asarray(
            img.stitch_8x8_blocks_back_together(cover_image_YCC.width, idct_blocks))

    stego_image_BGR = cv2.cvtColor(stego_image, cv2.COLOR_YCR_CB2BGR)
    final_stego_image = np.uint8(np.clip(stego_image_BGR, 0, 255))
    return final_stego_image

def decode(image):
    stego_image = cv2.imdecode(np.fromstring(image.read(), np.uint8), cv2.IMREAD_COLOR)
    stego_image_f32 = np.float32(stego_image)
    stego_image_YCC = img.YCC_Image(cv2.cvtColor(stego_image_f32, cv2.COLOR_BGR2YCrCb))

    dct_blocks = [cv2.dct(block) for block in stego_image_YCC.channels[0]]
    dct_quants = [np.around(np.divide(item, img.JPEG_STD_LUM_QUANT_TABLE)) for item in dct_blocks]
    sorted_coefficients = [zz.zigzag(block) for block in dct_quants]
    recovered_data = stego.extract_encoded_data_from_DCT(sorted_coefficients)
    recovered_data.pos = 0
    data_len = int(recovered_data.read('uint:32') / 8)
    extracted_data = bytes()
    for _ in range(data_len):
        extracted_data += struct.pack('>B', recovered_data.read('uint:8'))
    return extracted_data.decode('ascii')

st.set_page_config(page_title="Image Steganography")
st.title("Image Steganography")

st.sidebar.title("Options")
choice = st.sidebar.selectbox("Choose an option", ("Encode", "Decode"))

if choice == "Encode":
    st.subheader("Encode a message in an image")
    image = st.file_uploader("Upload an image", type=['png', 'jpg', 'jpeg'])
    message = st.text_area("Enter a message to hide")
    if st.button("Encode"):
        if image is not None and message:
            stego_image = encode(image, message)
            st.image(stego_image, caption="Stego Image", width="stretch")
            st.success("Message encoded successfully!")
            st.download_button("Download Stego Image", cv2.imencode('.png', stego_image)[1].tobytes(), "stego_image.png")
        else:
            st.warning("Please upload an image and enter a message")

elif choice == "Decode":
    st.subheader("Decode a message from an image")
    image = st.file_uploader("Upload an image", type=['png', 'jpg', 'jpeg'])
    if st.button("Decode"):
        if image is not None:
            message = decode(image)
            st.success(f"Decoded message: {message}")
        else:
            st.warning("Please upload an image")
