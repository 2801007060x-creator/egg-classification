
import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image
from pathlib import Path


# =====================================
# 1. إعدادات الموقع
# =====================================

st.set_page_config(
    page_title="Egg Classification",
    page_icon="🥚",
    layout="centered"
)


# =====================================
# 2. مسار النموذج
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "egg_model.keras"

IMAGE_SIZE = (256, 256)


# =====================================
# 3. أسماء الفئات
# =====================================

# في نموذج التدريب:
# 0 = Damaged
# 1 = Not Damaged

CLASS_0_LABEL = "البيضة متضررة أو مكسورة"

CLASS_1_LABEL = "البيضة سليمة"


# =====================================
# 4. تحميل النموذج
# =====================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "لم يتم العثور على ملف egg_model.keras"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# =====================================
# 5. عنوان الموقع
# =====================================

st.title("🥚 Egg Classification")

st.subheader("نظام تصنيف البيض")

st.write(
    "ارفع صورة البيضة لمعرفة هل هي سليمة أم متضررة."
)

st.divider()


# =====================================
# 6. رفع الصورة
# =====================================

uploaded_file = st.file_uploader(
    "اختر صورة البيضة",
    type=["jpg", "jpeg", "png"]
)


# =====================================
# 7. معالجة الصورة
# =====================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="الصورة المرفوعة",
            width=350
        )

    except Exception as e:

        st.error(f"تعذر فتح الصورة: {e}")

        st.stop()


    # =====================================
    # 8. زر التنبؤ
    # =====================================

    if st.button(
        "Predict - تحليل الصورة",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("جاري تحليل الصورة..."):

                # تحميل النموذج
                model = load_model()

                # تغيير حجم الصورة
                image_resized = image.resize(
                    IMAGE_SIZE,
                    Image.Resampling.BILINEAR
                )

                # تحويل الصورة إلى Array
                img_array = np.asarray(
                    image_resized,
                    dtype=np.float32
                )

                # مهم:
                # لا نقسم على 255
                # لأن النموذج الحالي تدرب على قيم 0 إلى 255

                # إضافة بعد الـ Batch
                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                # التنبؤ
                prediction = model.predict(
                    img_array,
                    verbose=0
                )

                probability = float(
                    prediction.reshape(-1)[0]
                )

                # =================================
                # 9. تحديد النتيجة
                # =================================

                if probability >= 0.5:

                    result = CLASS_1_LABEL

                    confidence = probability

                    st.success(
                        "✅ البيضة سليمة"
                    )

                else:

                    result = CLASS_0_LABEL

                    confidence = 1 - probability

                    st.error(
                        "❌ البيضة متضررة أو مكسورة"
                    )


                # =================================
                # 10. عرض النتيجة
                # =================================

                st.divider()

                st.subheader("نتيجة التصنيف")

                st.write(result)

                st.metric(
                    label="نسبة ثقة النموذج",
                    value=f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)

                st.caption(
                    "النتيجة ناتجة عن نموذج "
                    "التعلم العميق CNN."
                )


        except Exception as e:

            st.error("حدث خطأ أثناء تحليل الصورة")

            st.exception(e)


# =====================================
# نهاية التطبيق
# =====================================
