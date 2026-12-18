# Nền tảng MLOps dự đoán khách hàng rời bỏ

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

## Demo

| Dịch vụ | Đường dẫn |
|---|---|
| Backend FastAPI | [churn-prediction-mlops.onrender.com](https://churn-prediction-mlops.onrender.com) |
| Tài liệu API | [churn-prediction-mlops.onrender.com/docs](https://churn-prediction-mlops.onrender.com/docs) |
| Dashboard Streamlit | [Hugging Face Spaces](https://huggingface.co/spaces/gaurav-S8/churn-prediction-mlops) |

> **Lưu ý:** Các API endpoint, ngoại trừ `/` và `/health`, đều yêu cầu API key. UptimeRobot gửi request đến `/health` mỗi 5 phút để hạn chế tình trạng cold start. Tuy vậy, với gói miễn phí của Render, request đầu tiên vẫn có thể mất khoảng 30 giây để khởi động dịch vụ.

## Giới thiệu

Dự án xây dựng một hệ thống MLOps cho bài toán dự đoán khách hàng có khả năng rời bỏ dịch vụ (customer churn). Mô hình dự đoán sử dụng weighted ensemble kết hợp ba thuật toán: LightGBM, XGBoost và CatBoost.

Ngoài phần huấn luyện, dự án còn triển khai các thành phần phục vụ và theo dõi mô hình sau khi đưa vào sử dụng. Optuna được dùng để tối ưu hyperparameter, còn MLflow quản lý các lần chạy thí nghiệm và artifact. Ở phía serving, FastAPI cung cấp API dự đoán, A/B testing và các chức năng giải thích bằng SHAP. Evidently AI hỗ trợ kiểm tra data drift. Các prediction log và thông tin về mô hình được lưu trong Neon Postgres.

Backend được đóng gói bằng Docker và triển khai trên Render; dashboard Streamlit chạy trên Hugging Face Spaces. GitHub Actions đảm nhiệm việc kiểm thử và tự động triển khai khi có thay đổi trên nhánh deploy.

## Kết quả mô hình

**Validation ROC-AUC (OOF): 0.9162**

| Mô hình | OOF ROC-AUC |
|---|---:|
| LightGBM | 0.9147 |
| XGBoost | 0.9154 |
| CatBoost | 0.9150 |
| **Weighted Ensemble** | **0.9162** |

Weighted ensemble cho kết quả ROC-AUC cao nhất trong các mô hình được thử nghiệm. Trọng số kết hợp được tìm bằng Optuna qua 500 trials, dựa trên các dự đoán out-of-fold.

## Các chức năng chính

- **Weighted Ensemble:** Kết hợp dự đoán từ LightGBM, XGBoost và CatBoost. Trọng số của từng mô hình được tối ưu bằng Optuna; quá trình đánh giá sử dụng Stratified K-Fold cross-validation.
- **A/B Testing:** Cho phép định tuyến request giữa Champion Model và Challenger Model trong lúc suy luận. Thông tin lineage của mô hình được theo dõi bằng MLflow.
- **Data Drift Detection:** Evidently AI so sánh dữ liệu request thực tế với tập reference, tính toán mức độ drift theo từng feature và tạo báo cáo HTML tương tác.
- **Model Explainability:** SHAP TreeExplainer được dùng để xem mức độ đóng góp của từng feature vào kết quả dự đoán.
- **Model Registry:** Lưu thông tin phiên bản mô hình, lineage, hyperparameter, ROC-AUC và độ trễ suy luận thực tế trong Postgres.
- **API và vận hành:** Có xác thực API key, giới hạn request bằng slowapi, connection pooling, background task để ghi log và cache request ở phía Streamlit.
- **CI/CD:** GitHub Actions tự động chạy pytest. Khi kiểm thử thành công, quy trình triển khai được kích hoạt cho Render và Hugging Face Spaces.
- **Dashboard:** Streamlit cung cấp các trang dự đoán, giải thích kết quả, benchmark, theo dõi drift, xem báo cáo A/B testing và model registry.

## Kiến trúc hệ thống

### Pipeline tổng thể

Sơ đồ dưới đây mô tả luồng chính của hệ thống: bắt đầu từ dữ liệu huấn luyện, tiếp đến triển khai mô hình, phục vụ dự đoán và theo dõi hoạt động sau triển khai. Kết quả monitoring cũng được dùng làm tín hiệu để xem xét một chu kỳ huấn luyện mới.

![Pipeline MLOps dự đoán khách hàng rời bỏ](docs/mlops-pipeline.png)

### Các giai đoạn trong pipeline

Có thể chia pipeline thành ba phần: huấn luyện mô hình, phục vụ và giám sát mô hình, cùng với vòng phản hồi để xem xét retraining.

1. **Model Training Pipeline:** Dữ liệu khách hàng được kiểm tra và tiền xử lý trước khi đưa vào Optuna và Stratified K-Fold. LightGBM, XGBoost và CatBoost được huấn luyện, sau đó dự đoán out-of-fold của từng mô hình được dùng để tối ưu trọng số cho weighted ensemble (`w1`, `w2`, `w3`). MLflow lưu lại experiment, metric, artifact và thông tin lineage. Dựa trên kết quả đánh giá, mô hình phù hợp được chọn làm **Champion Model**.
2. **Production Serving & Monitoring:** Champion Model được đóng gói trong Docker và cung cấp thông qua FastAPI. Client gửi request đến `POST /predict`; API trả về xác suất hoặc nhãn churn, đồng thời ghi lại prediction log vào PostgreSQL. Dữ liệu log này được sử dụng cho các bước theo dõi tiếp theo.
3. **Feedback Loop:** Khi dữ liệu thực tế đã có nhãn, hệ thống có thể theo dõi các chỉ số Recall, F1 và ROC-AUC. Evidently được dùng để kiểm tra data drift. Nếu các chỉ số vượt ngưỡng đã đặt, hệ thống phát tín hiệu cần retraining. Theo thiết kế pipeline, Airflow đảm nhiệm vai trò kích hoạt quy trình thu thập dữ liệu mới có nhãn và đưa dữ liệu trở lại bước huấn luyện.

### Luồng xử lý của endpoint `/predict`

Khi nhận được request, API thực hiện lần lượt các bước sau:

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

## Quy trình huấn luyện Machine Learning

Các mô hình được huấn luyện trên tập dữ liệu [Kaggle PS S6E3](https://www.kaggle.com/competitions/playground-series-s6e3), gồm 594.194 dòng dữ liệu. Dự án sử dụng ba thuật toán gradient boosting là LightGBM, XGBoost và CatBoost, sau đó kết hợp chúng thành weighted ensemble. Mục tiêu tối ưu là ROC-AUC trên các dự đoán out-of-fold.

Quy trình gồm các bước chính:

- **Tiền xử lý dữ liệu:** Kiểm tra schema, mã hóa các biến phân loại và xử lý những giá trị đặc thù, chẳng hạn `No internet service`.
- **Feature Engineering:** Bổ sung các feature dẫn xuất như `TENURE × MONTHLY_CHARGES`, tỷ lệ chi tiêu, số lượng dịch vụ đang sử dụng và chỉ báo thanh toán dạng nhị phân.
- **Validation:** Sử dụng Stratified K-Fold cross-validation để đánh giá các mô hình trên những fold khác nhau.
- **Hyperparameter Tuning:** Optuna tìm các giá trị phù hợp cho learning rate, độ sâu cây và những tham số subsampling.
- **Ensemble:** Dựa trên dự đoán Out-of-Fold, Optuna thực hiện 500 trials để tìm trọng số kết hợp. Xác suất cuối cùng được tính bằng trung bình có trọng số của ba mô hình.
- **Experiment Tracking:** Các lần chạy được ghi vào MLflow, bao gồm parameter, ROC-AUC và artifact của mô hình.

### Suy luận bằng weighted ensemble

Các mô hình cùng trọng số ensemble được lưu dưới dạng file `.pkl` và nạp từ Docker image khi dịch vụ khởi động. Xác suất churn cuối cùng được tính như sau:

```python
final_probability = (w_lgb * p_lgb) + (w_xgb * p_xgb) + (w_cat * p_cat)
```

Trong đó, `p_lgb`, `p_xgb` và `p_cat` lần lượt là xác suất dự đoán từ LightGBM, XGBoost và CatBoost; `w_lgb`, `w_xgb`, `w_cat` là trọng số tương ứng. Nếu xác suất cuối cùng lớn hơn `0.5`, khách hàng được phân loại là **churn**.

## Triển khai mô hình và lưu prediction log

Sau khi hoàn tất huấn luyện và lựa chọn Champion Model, mô hình được đóng gói vào Docker image và phục vụ thông qua FastAPI. Khi client gọi endpoint `POST /predict`, request được xác thực và kiểm tra dữ liệu đầu vào trước khi đi qua preprocessing và weighted ensemble.

```text
Client → POST /predict → kiểm tra API key và payload
       → preprocessing dùng chung → weighted ensemble
       → trả kết quả dự đoán cho Client
       → ghi prediction log và input vào PostgreSQL
```

PostgreSQL lưu cả kết quả dự đoán lẫn dữ liệu đầu vào của request. Nhờ có log gắn với request và model, hệ thống có dữ liệu để truy vết kết quả cũng như phục vụ các bước monitoring.

## Monitoring và điều kiện retraining

Hệ thống theo dõi mô hình theo hai hướng. **Performance Monitoring** đánh giá chất lượng dự đoán bằng Recall, F1 và ROC-AUC khi dữ liệu thực tế đã có nhãn. Trong khi đó, **Data Drift Detection** sử dụng Evidently để so sánh phân phối dữ liệu production với tập reference, đồng thời theo dõi drift share và PSI trên từng feature.

Một chu kỳ retraining được xem xét khi xuất hiện ít nhất một trong các điều kiện sau:

| Tín hiệu | Điều kiện kích hoạt |
|---|---|
| Data drift | Drift share `≥ 30%` |
| PSI | PSI `> 0.2` trong **2 lần kiểm tra liên tiếp** |
| Recall | Recall `< 0.70` |
| F1-score | F1-score `< 0.70` |

Nếu chưa có điều kiện nào bị vi phạm, hệ thống tiếp tục theo dõi. Khi một trong các ngưỡng trên được chạm tới, Airflow được dùng làm trigger cho quy trình retraining theo thiết kế: thu thập dữ liệu mới đã có nhãn, tiền xử lý, tuning và cross-validation, huấn luyện lại ba mô hình, tối ưu weighted ensemble, ghi nhận kết quả vào MLflow rồi chọn Champion Model mới.

## Các API endpoint

Ngoại trừ hai endpoint `/` và `/health`, các endpoint còn lại yêu cầu header xác thực API key.

| Phương thức | Endpoint | Chức năng |
|---|---|---|
| `GET` | `/` | Endpoint gốc |
| `GET` | `/health` | Kiểm tra trạng thái dịch vụ; được UptimeRobot sử dụng |
| `POST` | `/predict` | Trả về xác suất churn theo thời gian thực, có định tuyến A/B |
| `POST` | `/explain` | Trả về mức đóng góp của các feature bằng SHAP |
| `GET` | `/drift` | Kiểm tra data drift bằng Evidently AI |
| `GET` | `/drift/report` | Tạo báo cáo drift HTML tương tác từ Evidently |
| `GET` | `/benchmark` | Đo độ trễ suy luận của từng mô hình (min/avg/max/p95) |
| `GET` | `/ab-report` | So sánh kết quả dự đoán của Champion và Challenger |
| `GET` | `/model-registry` | Xem phiên bản mô hình đang hoạt động và thông tin lineage |

Có thể xem danh sách endpoint, tham số và cấu trúc response tại [tài liệu API `/docs`](https://churn-prediction-mlops.onrender.com/docs).

## Công nghệ sử dụng

| Nhóm | Công nghệ |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| Machine Learning | LightGBM, XGBoost, CatBoost, Scikit-learn |
| Tối ưu hyperparameter | Optuna |
| Theo dõi thí nghiệm | MLflow |
| Giải thích mô hình | SHAP |
| Phát hiện drift | Evidently AI |
| Cơ sở dữ liệu | Neon Postgres (psycopg2, connection pooling) |
| Đóng gói và triển khai | Docker, Render, Hugging Face Spaces |
| Giao diện | Streamlit, Plotly |
| CI/CD | GitHub Actions |
| Orchestration | Airflow (được thiết kế làm trigger cho retraining dựa trên kết quả monitoring) |
| Bảo mật | Xác thực API key, giới hạn tốc độ bằng slowapi, CORS |
| Giám sát dịch vụ | UptimeRobot |

## Cấu trúc dự án

```text
churn-prediction-mlops/
├── app/                                - Ứng dụng FastAPI
│   ├── main.py                         - Điểm khởi chạy, endpoint, vòng đời ứng dụng
│   ├── schemas.py                      - Kiểm tra input bằng Pydantic
│   ├── predict.py                      - Suy luận, định tuyến A/B và giải thích SHAP
│   ├── drift.py                        - Phát hiện drift bằng Evidently
│   ├── benchmark.py                    - Benchmark độ trễ từng mô hình
│   ├── registry.py                     - Đồng bộ model registry
│   ├── monitoring.py                   - Lấy input gần đây
│   ├── load_model.py                   - Nạp mô hình có cache
│   ├── db.py                           - Connection pool Postgres
│   ├── logging.py                      - Ghi prediction log và input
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
│   └── reference.csv                   - Tập dữ liệu tham chiếu để phát hiện drift
├── tests/
│   └── test_api.py                     - Test bằng pytest
├── utils/
│   ├── preprocess.py                   - Feature engineering dùng chung
│   ├── generate_reference_set.py        - Tạo tập dữ liệu tham chiếu drift
│   └── generate_dummy_requests.py       - Tiện ích mô phỏng drift
├── .github/workflows/ci.yml             - GitHub Actions CI/CD
├── .env.example                         - Mẫu biến môi trường
├── .gitattributes                       - Cấu hình Git LFS và line ending
├── .gitignore                            - Các file loại trừ khỏi Git
├── .dockerignore                         - Các file loại trừ khi build Docker
├── Dockerfile                            - Container FastAPI
├── docker-compose.yml                    - Môi trường phát triển cục bộ
├── docs/
│   └── mlops-pipeline.png                - Sơ đồ pipeline training, production và monitoring
├── README.md                             - Tài liệu dự án
├── requirements.txt                      - Dependency của FastAPI
└── setup.py                              - Cài đặt package cho import cục bộ
```

## Chạy dự án trên máy local

Trước khi khởi chạy, cần chuẩn bị một cơ sở dữ liệu PostgreSQL. Có thể sử dụng Neon với gói miễn phí và khai báo connection string trong biến môi trường `DATABASE_URL`.

```bash
# Clone repository
git clone https://github.com/zerosuNLD/mlops-.git
cd mlops-

# Cài đặt dependency
pip install -r requirements.txt
pip install -e .

# Tạo file cấu hình môi trường
cp .env.example .env        # chạy FastAPI cục bộ
cp .env.example .env.docker # chạy FastAPI bằng Docker
# Điền DATABASE_URL và API_KEY vào cả hai file

# API_URL là địa chỉ backend mà frontend Streamlit sẽ gọi.
# Khi phát triển cục bộ: http://localhost:8000
# Khi dùng backend đã deploy, ví dụ Render: https://<your-backend>.onrender.com

# Khởi chạy FastAPI bằng Docker
docker-compose up --build

# Hoặc chạy FastAPI trực tiếp trên máy
fastapi dev app/main.py

# Khởi chạy dashboard Streamlit ở terminal riêng
cd streamlit_app
streamlit run app.py
```

Cần điền đầy đủ thông tin trong `.env` và `.env.docker` trước khi chạy. Không đưa các file này lên Git repository.

## CI/CD với GitHub Actions

GitHub Actions được dùng để tự động kiểm thử và triển khai dự án. Mỗi khi có commit được push lên nhánh `deploy`, workflow sẽ thực hiện các bước:

1. Cài đặt dependency trên một môi trường Ubuntu mới.
2. Chạy 5 bài kiểm thử pytest, bao gồm kiểm tra health endpoint, root endpoint, payload, cấu trúc response và dữ liệu đầu vào.
3. Nếu các bài test thành công, kích hoạt triển khai backend trên Render.
4. Đồng bộ mã nguồn giao diện Streamlit lên Hugging Face Spaces.

### Luồng CI/CD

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
          ▼
      ┌───┴───────────┐
      │               │
      ▼               ▼
Triển khai Render   Đồng bộ HF Spaces
 (FastAPI API)      (Giao diện Streamlit)
      │               │
      └───────┬───────┘
              │
              ▼
       Hoàn tất triển khai
```

## Hướng phát triển

Một số phần có thể tiếp tục được hoàn thiện để hệ thống vận hành ổn định hơn khi quy mô dữ liệu và lưu lượng request tăng:

- **Triển khai Kubernetes:** Chạy nhiều pod và tự động mở rộng theo chiều ngang khi nhu cầu suy luận tăng.
- **Tự động promote mô hình:** Bổ sung cơ chế chuyển đổi Champion/Challenger dựa trên ngưỡng ROC-AUC đo được trong môi trường thực tế.
- **Feature Store:** Quản lý feature tập trung để hạn chế sự khác biệt giữa dữ liệu dùng khi training và khi serving.
- **Hoàn thiện pipeline retraining:** Xây dựng DAG Airflow để thu thập dữ liệu mới có nhãn và tự động huấn luyện lại khi phát hiện drift hoặc hiệu năng giảm dưới ngưỡng.
- **Asynchronous Inference:** Kết hợp Celery và Redis để xử lý các request dự đoán không đồng bộ, hướng tới throughput cao hơn.
- **Monitoring hạ tầng:** Bổ sung Prometheus và Grafana để thu thập metric, xây dựng dashboard và cảnh báo về trạng thái API, độ trễ suy luận và mức sử dụng tài nguyên.
