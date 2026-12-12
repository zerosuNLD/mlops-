# Nền tảng MLOps dự đoán khách hàng rời bỏ theo thời gian thực

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?style=flat&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat&logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI/CD-2088FF?style=flat&logo=githubactions&logoColor=white)
![Render](https://img.shields.io/badge/Render-Deployment-46E3B7?style=flat&logo=render&logoColor=black)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Spaces-FFD21E?style=flat&logo=huggingface&logoColor=black)
![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Tuning-5A0FC8?style=flat)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF6B6B?style=flat)
![Evidently](https://img.shields.io/badge/Evidently-Drift%20Detection-6B4FBB?style=flat)
![Neon](https://img.shields.io/badge/Neon-Cloud%20Postgres-00E599?style=flat&logo=neon&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

## Liên kết bản demo

| Dịch vụ | URL |
|---|---|
| Backend FastAPI | [churn-prediction-mlops.onrender.com](https://churn-prediction-mlops.onrender.com) |
| Tài liệu API | [churn-prediction-mlops.onrender.com/docs](https://churn-prediction-mlops.onrender.com/docs) |
| Dashboard Streamlit | [Hugging Face Spaces](https://huggingface.co/spaces/gaurav-S8/churn-prediction-mlops) |

> **Lưu ý:** Tất cả endpoint API, ngoại trừ `/health` và `/`, đều yêu cầu API key.
> UptimeRobot gọi `/health` mỗi 5 phút để giảm thời gian khởi động nguội.
> Instance trên Render vẫn có thể mất khoảng 30 giây để khởi động ở request đầu tiên (gói miễn phí).

## Tổng quan

Đây là nền tảng MLOps cấp production dùng để dự đoán khách hàng rời bỏ theo thời gian thực. Hệ thống sử dụng ensemble có trọng số gồm LightGBM, XGBoost và CatBoost

Hệ thống triển khai đầy đủ vòng đời MLOps: huấn luyện mô hình được tối ưu bằng Optuna và theo dõi thí nghiệm bằng MLflow, dịch vụ suy luận FastAPI có A/B testing, giải thích bằng SHAP và phát hiện drift bằng Evidently AI. Neon Postgres lưu trữ các dự đoán, metadata mô hình và log suy luận. Dịch vụ FastAPI được đóng gói bằng Docker và triển khai trên Render; dashboard Streamlit được lưu trữ trên Hugging Face Spaces. Toàn bộ quy trình triển khai được tự động hóa bằng GitHub Actions CI/CD.

## Kết quả
**Validation ROC-AUC (OOF)**: **0.9162** 
### Hiệu năng mô hình

| Mô hình | OOF ROC-AUC |
|---|---|
| LightGBM | 0.9147 |
| XGBoost | 0.9154 |
| CatBoost | 0.9150 |
| **Weighted Ensemble** | **0.9162** |

Trọng số ensemble được tối ưu qua 500 lần chạy Optuna trên các dự đoán out-of-fold.

## Tính năng chính

- **Weighted Ensemble:** Kết hợp LightGBM, XGBoost và CatBoost bằng trọng số tối ưu từ Optuna cùng cross-validation Stratified K-Fold.
- **A/B Testing:** Định tuyến request giữa mô hình Champion và Challenger khi suy luận, kèm theo dõi lineage bằng MLflow.
- **Phát hiện drift:** Evidently AI so sánh request thực tế với dữ liệu tham chiếu, cung cấp điểm drift theo từng feature và báo cáo HTML tương tác.
- **Giải thích bằng SHAP:** Phân tích mức đóng góp của từng feature cho dự đoán bằng TreeExplainer.
- **Model Registry:** Registry trên Postgres theo dõi lineage, hyperparameter, ROC-AUC và độ trễ thực tế của mô hình.
- **Tính năng production:** Xác thực API key, giới hạn tốc độ bằng slowapi, connection pooling, background task ghi log và cache request ở Streamlit.
- **CI/CD:** GitHub Actions chạy pytest tự động và triển khai lên Render cùng Hugging Face Spaces khi build thành công.
- **Dashboard Streamlit:** Giao diện cho suy luận, giải thích, benchmark, phân tích drift, báo cáo A/B và giám sát registry.

## Kiến trúc hệ thống

### Tổng quan cấp cao

```text
Lớp huấn luyện:
Tập dữ liệu Kaggle → Tiền xử lý → Tối ưu hyperparameter bằng Optuna
        → Stratified K-Fold CV → LightGBM / XGBoost / CatBoost
        → Tối ưu trọng số ensemble (500 Optuna trial trên OOF)
        → Theo dõi thí nghiệm bằng MLflow
        → Các file .pkl được đóng gói vào Docker

Lớp phục vụ:
FastAPI trên Render (Docker)
        → /predict (A/B) | /explain (SHAP) | /drift (Evidently)
        → /benchmark | /ab-report | /model-registry
        → Neon Postgres (dự đoán, input, metric, registry)

Lớp giao diện:
Dashboard Streamlit trên Hugging Face Spaces
        → Dự đoán | Giải thích | Drift | Benchmark | A/B | Registry
```

### Luồng request của `/predict`

```text
Request từ client
  → Xác thực API key
  → Kiểm tra giới hạn tốc độ (slowapi - 10 request/phút)
  → Kiểm tra input bằng Pydantic
  → choose_model() - bộ định tuyến A/B
  → Feature Engineering (preprocess.py)
  → Suy luận Weighted Ensemble
  → Tạo ID dự đoán (uuid4)
  → Phản hồi JSON cho client
  → Background task ghi prediction + input thô vào Neon Postgres
```

## Quy trình Machine Learning

Quy trình huấn luyện ba mô hình gradient boosting (LightGBM, XGBoost và CatBoost) trên tập dữ liệu [Kaggle PS S6E3](https://www.kaggle.com/competitions/playground-series-s6e3) (594.194 dòng), sau đó kết hợp thành ensemble có trọng số được tối ưu cho ROC-AUC.

- **Tiền xử lý:** Kiểm tra schema, mã hóa biến phân loại và xử lý các giá trị đặc thù (ví dụ: `No internet service`).
- **Feature Engineering:** Tạo feature dẫn xuất như `TENURE × MONTHLY_CHARGES`, tỷ lệ chi tiêu, số lượng dịch vụ và chỉ báo thanh toán nhị phân.
- **Validation:** Cross-validation Stratified K-Fold cho tất cả mô hình.
- **Tối ưu hyperparameter:** Dùng Optuna để tối ưu learning rate, độ sâu cây và tham số subsampling.
- **Ensemble:** Dùng dự đoán Out-of-Fold để tối ưu trọng số qua 500 Optuna trial, sau đó kết hợp bằng trung bình có trọng số.
- **Theo dõi thí nghiệm:** Tất cả run được ghi vào MLflow cùng parameter, metric ROC-AUC và artifact mô hình.

### Suy luận

Mô hình và trọng số ensemble được nạp từ các file `.pkl` đã đóng gói vào Docker image trong thời điểm build. Xác suất rời bỏ cuối cùng:

```
final_probability = (w_lgb × p_lgb) + (w_xgb × p_xgb) + (w_cat × p_cat)
```

Xác suất lớn hơn `0.5` được phân loại là **churn**.

## Các endpoint API

> Tất cả endpoint, ngoại trừ `/` và `/health`, đều yêu cầu header xác thực.

| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/` | Endpoint gốc |
| `GET` | `/health` | Kiểm tra tình trạng, được UptimeRobot sử dụng |
| `POST` | `/predict` | Xác suất rời bỏ theo thời gian thực với định tuyến A/B |
| `POST` | `/explain` | Điểm đóng góp feature bằng SHAP |
| `GET` | `/drift` | Phát hiện drift dữ liệu bằng Evidently AI |
| `GET` | `/drift/report` | Báo cáo drift HTML tương tác của Evidently |
| `GET` | `/benchmark` | Đo thời gian suy luận từng mô hình (min/avg/max/p95) |
| `GET` | `/ab-report` | So sánh dự đoán Champion và Challenger |
| `GET` | `/model-registry` | Phiên bản mô hình đang hoạt động và thông tin lineage |

> Xem tài liệu API tương tác đầy đủ tại [`/docs`](https://churn-prediction-mlops.onrender.com/docs).

## Công nghệ sử dụng

| Nhóm | Công nghệ |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| ML | LightGBM, XGBoost, CatBoost, Scikit-learn |
| Tối ưu hyperparameter | Optuna |
| Theo dõi thí nghiệm | MLflow |
| Khả năng giải thích | SHAP |
| Phát hiện drift | Evidently AI |
| Cơ sở dữ liệu | Neon Postgres (psycopg2, connection pooling) |
| Triển khai | Docker, Render, Hugging Face Spaces |
| Giao diện | Streamlit, Plotly |
| CI/CD | GitHub Actions |
| Bảo mật | Xác thực API key, giới hạn tốc độ slowapi, CORS |
| Giám sát | UptimeRobot |

## Cấu trúc dự án

```
churn-prediction-mlops/
├── app/                                - Ứng dụng FastAPI
│   ├── main.py                         - Điểm khởi chạy, endpoint, vòng đời ứng dụng
│   ├── schemas.py                      - Kiểm tra input bằng Pydantic
│   ├── predict.py                      - Suy luận + định tuyến A/B + giải thích SHAP
│   ├── drift.py                        - Phát hiện drift bằng Evidently
│   ├── benchmark.py                    - Benchmark độ trễ từng mô hình
│   ├── registry.py                     - Đồng bộ model registry
│   ├── monitoring.py                   - Lấy input gần đây
│   ├── load_model.py                   - Nạp mô hình có cache
│   ├── db.py                           - Connection pool Postgres
│   ├── logging.py                      - Ghi log prediction + input
│   └── config/settings.py              - Cấu hình môi trường
├── models/
│   ├── champion/                       - Mô hình production đang hoạt động (.pkl)
│   └── challenger/                     - Mô hình ứng viên cho A/B testing
├── model_training/
│   ├── model_trainer.py                - Quy trình huấn luyện
│   ├── hyperparameter_optimizer.py     - Các Optuna study
│   ├── model_manager.py                - Xuất mô hình từ MLflow
│   └── mlflow_launcher.py              - Khởi chạy server MLflow
├── streamlit_app/                      - Dashboard giám sát Streamlit
│   ├── app.py                          - Điểm khởi chạy chính
│   ├── pages/                          - Dự đoán, giải thích, drift, benchmark, A/B, registry
│   ├── components/                     - Navbar, biểu mẫu khách hàng
│   ├── utils/                          - Gọi API, biểu đồ
│   ├── styles/                         - CSS toàn cục
│   ├── config/settings.py              - Cấu hình môi trường
│   ├── .streamlit/config.toml          - Cấu hình server Streamlit
│   ├── Dockerfile                      - Triển khai HF Spaces
│   └── requirements.txt                - Dependency của Streamlit
├── data/
│   ├── reference.csv                   - Tập dữ liệu tham chiếu để phát hiện drift
├── tests/
│   └── test_api.py                     - Test bằng pytest
├── utils/
│   ├── preprocess.py                   - Feature engineering dùng chung
│   ├── generate_reference_set.py       - Tạo tập dữ liệu tham chiếu drift
│   └── generate_dummy_requests.py      - Tiện ích mô phỏng drift
├── .github/workflows/ci.yml            - GitHub Actions CI/CD
├── .env.example                        - Mẫu biến môi trường
├── .gitattributes                      - Cấu hình Git LFS và line ending
├── .gitignore                          - Các file loại trừ khỏi Git
├── .dockerignore                       - Các file loại trừ khi build Docker
├── Dockerfile                          - Container FastAPI
├── docker-compose.yml                  - Môi trường phát triển cục bộ
├── README.md                           - Tài liệu dự án
├── requirements.txt                    - Dependency của FastAPI
└── setup.py                            - Cài đặt package cho import cục bộ
```

## Cài đặt cục bộ

> Cần một cơ sở dữ liệu Postgres (ví dụ [Neon](https://neon.tech) gói miễn phí). Cấu hình `DATABASE_URL` tương ứng.

```bash
# Clone repository
git clone https://github.com/zerosuNLD/mlops-.git
cd mlops-

# Cài đặt dependency
pip install -r requirements.txt
pip install -e .

# Cấu hình biến môi trường
cp .env.example .env        # chạy FastAPI cục bộ
cp .env.example .env.docker # chạy FastAPI bằng Docker
# Điền DATABASE_URL và API_KEY vào cả hai file

# API_URL cho frontend Streamlit biết backend FastAPI cần kết nối.
# Phát triển cục bộ: `http://localhost:8000`
# Backend đã triển khai (ví dụ Render): `https://<your-backend>.onrender.com`

# Khởi động FastAPI bằng Docker
docker-compose up --build

# HOẶC chạy FastAPI cục bộ
fastapi dev app/main.py

# Khởi động dashboard Streamlit (terminal riêng)
cd streamlit_app
streamlit run app.py
```

> Hãy điền `.env` và `.env.docker` trước khi khởi động. Không bao giờ commit các file này.

## Quy trình CI/CD

Dự án sử dụng **GitHub Actions** để tự động kiểm thử và triển khai.

Mỗi khi có push lên nhánh `deploy`:

1. Dependency được cài đặt trong môi trường Ubuntu mới.
2. 5 bài test pytest được chạy, bao phủ health, root, payload, cấu trúc response và kiểm tra input.
3. Render tự động được kích hoạt sau khi test thành công.
4. Giao diện Streamlit được đồng bộ lên Hugging Face Spaces.

### Luồng pipeline

```text
GitHub Push (nhánh deploy)
           │
           ▼
   GitHub Actions
           │
           ▼
  Cài đặt dependency
           │
           ▼
    Chạy bộ test Pytest
           │
     ┌─────┴─────┐
     │           │
     ▼           ▼
Triển khai Render  Đồng bộ HF Spaces
(FastAPI API)      (Giao diện Streamlit)
     │           │
     └─────┬─────┘
           │
           ▼
   Hoàn tất triển khai
```

## Hướng phát triển

- **Triển khai Kubernetes:** Tự động mở rộng số pod theo chiều ngang cho suy luận có lưu lượng cao.
- **Tự động promote mô hình:** Hoán đổi Champion/Challenger dựa trên ngưỡng ROC-AUC thực tế.
- **Feature store:** Registry feature tập trung để loại bỏ sai lệch giữa huấn luyện và phục vụ.
- **Pipeline retraining:** Tự động huấn luyện lại khi điểm drift của Evidently vượt ngưỡng.
- **Suy luận bất đồng bộ:** Hàng đợi Celery + Redis cho dự đoán không chặn với throughput cao.
- **Prometheus + Grafana:** Bổ sung thu thập metric, dashboard và cảnh báo cấp production cho sức khỏe API, hiệu năng suy luận và tài nguyên hệ thống.
