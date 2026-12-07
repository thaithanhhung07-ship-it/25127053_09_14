# MyTravelHelper — AI Virtual Travel Assistant

Ứng dụng trợ lý du lịch ảo sử dụng các mô hình NLP mã nguồn mở từ **Hugging Face** chạy hoàn toàn cục bộ trên CPU thông qua `transformers` và giao diện **Streamlit**.

## Cấu trúc tệp nộp bài (Exercise H)
- `MyTravelHelper_Notebook.ipynb`: Jupyter Notebook trình bày toàn bộ quy trình phân tích yêu cầu, kiến trúc hệ thống, cài đặt môi trường, tìm kiếm mô hình với `huggingface_hub` và kiểm thử từng tác vụ.
- `app.py`: Mã nguồn giao diện ứng dụng web Streamlit.
- `nlp_engine.py`: Module xử lý NLP độc lập (Sentiment Analysis, Aspect-Based Sentiment, Topic Detection, Intent Classification, NER).
- `requirements.txt`: Danh sách thư viện cần thiết (đã cấu hình cài đặt PyTorch bản CPU).

## Hướng dẫn chạy trên máy cục bộ
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Hướng dẫn triển khai lên Streamlit Community Cloud (Miễn phí)
1. Tạo một repository mới trên GitHub và tải lên 4 tệp: `app.py`, `nlp_engine.py`, `requirements.txt`, `README.md` (không tải thư mục cache mô hình).
2. Truy cập [https://share.streamlit.io/](https://share.streamlit.io/), kết nối tài khoản GitHub và chọn **New app**.
3. Chọn repository vừa tạo, nhánh `main`, tệp chính `app.py` và nhấn **Deploy!**.
