import re
from typing import Dict, List, Any
import streamlit as st
from transformers import pipeline
from huggingface_hub import HfApi

# Các hằng số cấu hình mô hình miễn phí chạy cục bộ trên CPU
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ZEROSHOT_MODEL = "valhalla/distilbart-mnli-12-3"
NER_MODEL = "dslim/bert-base-NER"


@st.cache_resource(show_spinner="Đang tải các mô hình Hugging Face vào bộ nhớ cục bộ...")
def load_pipelines():
    """Khởi tạo và cache các pipeline NLP trên CPU để tối ưu hiệu năng."""
    sentiment_pipe = pipeline(
        task="text-classification",
        model=SENTIMENT_MODEL,
        device=-1
    )
    zeroshot_pipe = pipeline(
        task="zero-shot-classification",
        model=ZEROSHOT_MODEL,
        device=-1
    )
    ner_pipe = pipeline(
        task="token-classification",
        model=NER_MODEL,
        aggregation_strategy="simple",
        device=-1
    )
    return sentiment_pipe, zeroshot_pipe, ner_pipe


def analyze_review(
    review_text: str,
    aspects: List[str] = None,
    candidate_topics: List[str] = None
) -> Dict[str, Any]:
    """
    Phân tích toàn diện bài đánh giá du lịch:
    1. Cảm xúc tổng thể (Overall Sentiment)
    2. Cảm xúc theo từng khía cạnh (Aspect-Based Sentiment Analysis)
    3. Nhận diện đa chủ đề (Topic Detection)
    """
    if aspects is None:
        aspects = ["price", "service", "rooms", "food"]
    if candidate_topics is None:
        candidate_topics = [
            "food",
            "accommodation",
            "price",
            "transportation",
            "sightseeing",
            "customer service"
        ]

    sentiment_pipe, zeroshot_pipe, _ = load_pipelines()

    # 1. Cảm xúc tổng thể
    overall_res = sentiment_pipe(review_text[:512])[0]

    # 2. Phân tích cảm xúc theo khía cạnh (tách mệnh đề theo dấu câu và từ nối tương phản)
    clauses = [
        c.strip()
        for c in re.split(r"[.!?;]|\bhowever\b|\bbut\b|\bthough\b", review_text, flags=re.IGNORECASE)
        if len(c.strip()) > 4
    ]
    if not clauses:
        clauses = [review_text]

    aspect_results = []
    for aspect in aspects:
        best_clause = None
        best_relevance = 0.0
        for clause in clauses:
            rel_out = zeroshot_pipe(clause, candidate_labels=[aspect, "unrelated"])
            rel_score = rel_out["scores"][rel_out["labels"].index(aspect)]
            if rel_score > best_relevance:
                best_relevance = rel_score
                best_clause = clause

        if best_clause and best_relevance >= 0.45:
            sent_out = sentiment_pipe(best_clause)[0]
            aspect_results.append({
                "aspect": aspect.capitalize(),
                "mentioned": True,
                "sentiment": sent_out["label"].upper(),
                "confidence": round(sent_out["score"] * 100, 2),
                "evidence": best_clause
            })
        else:
            aspect_results.append({
                "aspect": aspect.capitalize(),
                "mentioned": False,
                "sentiment": "N/A",
                "confidence": 0.0,
                "evidence": "Không đề cập rõ ràng"
            })

    # 3. Nhận diện đa chủ đề (Multi-label Zero-Shot Classification)
    topic_out = zeroshot_pipe(review_text, candidate_labels=candidate_topics, multi_label=True)
    topics = [
        {"topic": lbl, "score": round(sc * 100, 2)}
        for lbl, sc in zip(topic_out["labels"], topic_out["scores"])
    ]

    return {
        "overall_sentiment": overall_res["label"].upper(),
        "overall_confidence": round(overall_res["score"] * 100, 2),
        "aspects": aspect_results,
        "topics": topics
    }


def analyze_user_request(
    request_text: str,
    candidate_intents: List[str] = None
) -> Dict[str, Any]:
    """
    Phân tích câu yêu cầu của người dùng:
    1. Phân loại ý định (Intent Classification)
    2. Trích xuất thực thể (Named Entity Recognition + Time Regex)
    """
    if candidate_intents is None:
        candidate_intents = [
            "find a hotel",
            "book a tour",
            "ask for directions",
            "find restaurants",
            "book transportation",
            "general travel advice"
        ]

    _, zeroshot_pipe, ner_pipe = load_pipelines()

    # 1. Phân loại ý định
    intent_out = zeroshot_pipe(request_text, candidate_labels=candidate_intents)
    intents = [
        {"intent": lbl, "score": round(sc * 100, 2)}
        for lbl, sc in zip(intent_out["labels"], intent_out["scores"])
    ]

    # 2. Trích xuất thực thể bằng BERT-NER
    ner_out = ner_pipe(request_text)
    entities = [
        {
            "text": item["word"],
            "label": item["entity_group"],
            "score": round(item["score"] * 100, 2)
        }
        for item in ner_out
    ]

    # Bổ sung nhận diện mốc thời gian cơ bản
    time_patterns = r"\b(today|tonight|tomorrow|next\s+\w+|this\s+weekend|in\s+\d+\s+days?|\d+\s+nights?)\b"
    for match in re.finditer(time_patterns, request_text, flags=re.IGNORECASE):
        entities.append({
            "text": match.group(0),
            "label": "TIME",
            "score": 95.0
        })

    return {
        "top_intent": intents[0]["intent"],
        "top_confidence": intents[0]["score"],
        "all_intents": intents,
        "entities": entities
    }


def search_hub_models(task_tag: str, keyword: str = "", limit: int = 5) -> List[Dict[str, Any]]:
    """Tìm kiếm mô hình trên Hugging Face Hub bằng HfApi.list_models."""
    api = HfApi()
    models = api.list_models(
        search=keyword.strip() if keyword.strip() else None,
        pipeline_tag=task_tag,
        sort="downloads",
        limit=limit
    )
    results = []
    for m in models:
        results.append({
            "Model ID": m.id,
            "Downloads": getattr(m, "downloads", 0),
            "Likes": getattr(m, "likes", 0),
            "Pipeline Task": getattr(m, "pipeline_tag", task_tag)
        })
    return results
