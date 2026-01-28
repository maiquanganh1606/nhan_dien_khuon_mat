import streamlit as st
import cv2
import numpy as np
from PIL import Image

# --- CẤU HÌNH ---
# Copy danh sách tên từ file 3_nhan_dien.py của bạn sang đây
NAMES = ['unknown', 'Yen Nhi', 'Quang Anh', 'Tuan Hung', 'Duc Tuan']

# Đường dẫn file model
MODEL_PATH = 'trainer.yml'
# (Lưu ý: Nếu bạn để file trainer.yml trong thư mục trainer/ thì sửa thành 'trainer/trainer.yml')

st.title("🕵️ Hệ Thống Nhận Diện Khuôn Mặt AI")
st.write("Hệ thống sử dụng thuật toán LBPH để nhận diện khuôn mặt.")


# --- HÀM LOAD MODEL (Chạy 1 lần để tối ưu tốc độ) ---
@st.cache_resource
def load_model():
    # Load bộ nhận diện
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    try:
        recognizer.read(MODEL_PATH)
    except Exception as e:
        st.error(f"Lỗi không tìm thấy file model: {e}")
        return None, None

    # Load bộ phát hiện khuôn mặt (Haar Cascade)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return recognizer, face_cascade


recognizer, face_cascade = load_model()

# --- GIAO DIỆN NGƯỜI DÙNG ---
# Cho phép người dùng chọn: Chụp ảnh trực tiếp hoặc Upload ảnh
option = st.radio("Chọn phương thức đầu vào:", ("Chụp ảnh Webcam", "Upload ảnh có sẵn"))

image_input = None

if option == "Chụp ảnh Webcam":
    # Widget camera của Streamlit
    image_input = st.camera_input("Hãy nhìn thẳng vào camera và chụp ảnh")
else:
    image_input = st.file_uploader("Tải ảnh lên (jpg, png)", type=['jpg', 'png', 'jpeg'])

# --- XỬ LÝ NHẬN DIỆN ---
if image_input is not None and recognizer is not None:
    # 1. Chuyển ảnh upload/camera thành định dạng OpenCV hiểu
    image = Image.open(image_input)
    img_array = np.array(image.convert('RGB'))

    # OpenCV dùng BGR, nhưng Streamlit dùng RGB. detection cần Gray.
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # 2. Phát hiện khuôn mặt
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) == 0:
        st.warning("Không tìm thấy khuôn mặt nào trong ảnh!")
    else:
        st.success(f"Tìm thấy {len(faces)} khuôn mặt.")

        # Vẽ hình chữ nhật và ghi tên
        for (x, y, w, h) in faces:
            # Cắt vùng mặt để dự đoán
            roi_gray = gray[y:y + h, x:x + w]

            try:
                # Dự đoán
                id, confidence = recognizer.predict(roi_gray)

                # Logic xử lý confidence giống file cũ của bạn
                if confidence < 100:
                    name = NAMES[id]
                    accuracy = round(100 - confidence)
                    label = f"{name} ({accuracy}%)"
                    color = (0, 255, 0)  # Màu xanh lá (RGB)
                else:
                    name = "Unknown"
                    label = "Unknown"
                    color = (255, 0, 0)  # Màu đỏ (RGB)

                # Vẽ lên ảnh (Lưu ý: img_array đang là RGB)
                cv2.rectangle(img_array, (x, y), (x + w, y + h), color, 2)
                cv2.putText(img_array, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            except Exception as e:
                st.write(f"Lỗi dự đoán: {e}")

        # 3. Hiển thị ảnh kết quả lên Web
        st.image(img_array, caption="Kết quả nhận diện", use_column_width=True)