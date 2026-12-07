import streamlit as st
import pandas as pd
from nlp_engine import (
    analyze_review,
    analyze_user_request,
    search_hub_models,
    SENTIMENT_MODEL,
    ZEROSHOT_MODEL,
    NER_MODEL,
)

st.set_page_config(
    page_title="MyTravelHelper - AI Travel Assistant",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ MyTravelHelper — Trợ lý Du lịch Ảo (Local Hugging Face NLP)")
st.caption(
    "Ứng dụng phân tích đánh giá du lịch và hiểu ngôn ngữ tự nhiên chạy hoàn toàn miễn phí trên CPU "
    "với thư viện Hugging Face Transformers & Streamlit."
)

with st.sidebar:
    st.header("⚙️ Thông tin Mô hình Cục bộ")
    st.info(
        f"**1. Sentiment Analysis:**\n`{SENTIMENT_MODEL}`\n\n"
        f"**2. Zero-Shot (ABSA, Topics, Intent):**\n`{ZEROSHOT_MODEL}`\n\n"
        f"**3. Named Entity Recognition:**\n`{NER_MODEL}`"
    )
    st.markdown("---")
    st.markdown("**Trạng thái:** Chạy cục bộ (CPU Mode — 100% Free)")

tab1, tab2, tab3 = st.tabs([
    "📝 Phân tích Đánh giá (Review Analyzer)",
    "🧭 Phân tích Yêu cầu (Request NLU)",
    "🔍 Khám phá Hugging Face Hub"
])

# ==================== TAB 1: REVIEW ANALYZER ====================
with tab1:
    st.subheader("Phân tích Cảm xúc, Khía cạnh (ABSA) & Chủ đề Đánh giá")
    default_review = (
        "We stayed at Sunrise Resort in Da Nang for 3 nights. "
        "The room was spotless with a breathtaking ocean view, and the breakfast food was super delicious. "
        "However, the check-in service at reception was quite slow and the room price was a bit expensive."
    )
    review_input = st.text_area("Nhập nội dung đánh giá chuyến đi / khách sạn (Tiếng Anh):", value=default_review, height=130)

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        selected_aspects = st.multiselect(
            "Chọn các khía cạnh cần phân tích cảm xúc:",
            options=["price", "service", "rooms", "food", "location", "cleanliness"],
            default=["price", "service", "rooms", "food"]
        )
    with col_cfg2:
        selected_topics = st.multiselect(
            "Chọn danh sách chủ đề cần nhận diện:",
            options=["food", "accommodation", "price", "transportation", "sightseeing", "customer service"],
            default=["food", "accommodation", "price", "transportation", "sightseeing"]
        )

    if st.button("Phân tích Đánh giá", type="primary", key="btn_review"):
        if not review_input.strip():
            st.warning("Vui lòng nhập nội dung đánh giá trước khi phân tích.")
        else:
            with st.spinner("Đang chạy mô hình phân tích cảm xúc và chủ đề..."):
                res = analyze_review(review_input, selected_aspects, selected_topics)

            st.markdown("### 1. Cảm xúc tổng thể (Overall Sentiment)")
            sent_label = res["overall_sentiment"]
            conf = res["overall_confidence"]
            if sent_label == "POSITIVE":
                st.success(f"**TÍCH CỰC (POSITIVE)** — Độ tin cậy: **{conf}%**")
            elif sent_label == "NEGATIVE":
                st.error(f"**TIÊU CỰC (NEGATIVE)** — Độ tin cậy: **{conf}%**")
            else:
                st.warning(f"**TRUNG TÍNH (NEUTRAL)** — Độ tin cậy: **{conf}%**")

            st.markdown("### 2. Phân tích Cảm xúc theo Khía cạnh (Aspect-Based Sentiment)")
            df_aspects = pd.DataFrame(res["aspects"])
            df_aspects.columns = ["Khía cạnh", "Được đề cập", "Cảm xúc", "Độ tin cậy (%)", "Mệnh đề trích xuất"]
            st.dataframe(df_aspects, use_container_width=True, hide_index=True)

            st.markdown("### 3. Các chủ đề được nhắc tới (Topic Detection)")
            for t in res["topics"]:
                col_t1, col_t2 = st.columns([1, 4])
                with col_t1:
                    st.write(f"**{t['topic'].capitalize()}**")
                with col_t2:
                    st.progress(min(int(t["score"]), 100), text=f"{t['score']}%")

# ==================== TAB 2: TRAVEL REQUEST NLU ====================
with tab2:
    st.subheader("Phân loại Ý định (Intent) & Trích xuất Thực thể (NER)")
    default_req = "I want to book a tour to Ha Long Bay or find a nice hotel in Hanoi for next weekend."
    req_input = st.text_input("Nhập yêu cầu du lịch của người dùng:", value=default_req)

    custom_intents = st.multiselect(
        "Danh sách ý định (Intents) hệ thống hỗ trợ:",
        options=[
            "find a hotel",
            "book a tour",
            "ask for directions",
            "find restaurants",
            "book transportation",
            "general travel advice"
        ],
        default=[
            "find a hotel",
            "book a tour",
            "ask for directions",
            "find restaurants",
            "book transportation"
        ]
    )

    if st.button("Phân tích Yêu cầu", type="primary", key="btn_req"):
        if not req_input.strip():
            st.warning("Vui lòng nhập câu yêu cầu.")
        else:
            with st.spinner("Đang nhận diện ý định và trích xuất thực thể..."):
                nlu_res = analyze_user_request(req_input, custom_intents)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Ý định được xác định (Detected Intent)")
                st.info(f"🎯 **{nlu_res['top_intent'].upper()}** (Độ tin cậy: **{nlu_res['top_confidence']}%**)")
                df_intents = pd.DataFrame(nlu_res["all_intents"])
                df_intents.columns = ["Ý định (Intent)", "Xác suất (%)"]
                st.dataframe(df_intents, use_container_width=True, hide_index=True)

            with c2:
                st.markdown("### Thực thể trích xuất (Extracted Entities)")
                if nlu_res["entities"]:
                    df_ent = pd.DataFrame(nlu_res["entities"])
                    df_ent.columns = ["Từ / Cụm từ", "Loại thực thể", "Độ tin cậy (%)"]
                    st.dataframe(df_ent, use_container_width=True, hide_index=True)
                else:
                    st.write("Không tìm thấy thực thể địa danh/tổ chức/thời gian cụ thể trong câu.")

# ==================== TAB 3: MODEL HUB EXPLORER ====================
with tab3:
    st.subheader("Tra cứu Mô hình trên Hugging Face Hub (`HfApi.list_models`)")
    col_h1, col_h2, col_h3 = st.columns([2, 2, 1])
    with col_h1:
        task_choice = st.selectbox(
            "Chọn Pipeline Task:",
            options=["text-classification", "zero-shot-classification", "token-classification"]
        )
    with col_h2:
        search_kw = st.text_input("Từ khóa tìm kiếm (tùy chọn):", value="roberta")
    with col_h3:
        limit_num = st.number_input("Số lượng:", min_value=1, max_value=20, value=5)

    if st.button("Tìm kiếm trên Hub", key="btn_hub"):
        with st.spinner("Đang truy vấn Hugging Face Hub API..."):
            hub_models = search_hub_models(task_choice, search_kw, int(limit_num))
        if hub_models:
            st.dataframe(pd.DataFrame(hub_models), use_container_width=True, hide_index=True)
        else:
            st.warning("Không tìm thấy mô hình phù hợp.")
