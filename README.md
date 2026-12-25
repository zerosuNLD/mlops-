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
- **CI/CD:** GitHub Actions chạy pytest tự động và triển khai API lên Render khi build thành công. Dashboard Streamlit chạy local.
- **Dashboard Streamlit:** Giao diện cho suy luận, giải thích, benchmark, phân tích drift, báo cáo A/B và giám sát registry.

## Kiến trúc hệ thống

### Pipeline chính

Sơ đồ dưới đây là luồng end-to-end của hệ thống, từ dữ liệu huấn luyện đến phục vụ dự đoán, giám sát và kích hoạt chu kỳ huấn luyện mới.

![Pipeline MLOps dự đoán khách hàng rời bỏ](docs/mlops-pipeline.png)

### Phân tích pipeline

Pipeline được chia thành hai vùng chính và một vòng lặp phản hồi:

1. **Model Training Pipeline:** Dữ liệu khách hàng rời bỏ được tiền xử lý trước khi đi qua Optuna và Stratified K-Fold. Ba mô hình CatBoost, XGBoost và LightGBM được huấn luyện song song. Các dự đoán được kết hợp bằng weighted ensemble với các trọng số `w1`, `w2`, `w3`, sau đó MLflow ghi lại experiment, metric, artifact và lineage. Bước Model Selection chọn ra **Champion Model** để đưa vào production.
2. **Production & Monitoring:** Champion Model được đóng gói cùng Docker và phục vụ qua FastAPI. Client gửi request bằng `POST /predict`, API trả về xác suất/kết quả churn và ghi prediction log vào PostgreSQL. Các log này là nguồn dữ liệu cho monitoring hiệu năng và drift.
3. **Feedback loop:** Performance Monitoring theo dõi Recall, F1 và ROC-AUC; Evidently phát hiện data drift. Khi chưa vi phạm điều kiện, hệ thống tiếp tục monitoring. Khi có tín hiệu cần retraining, Airflow kích hoạt quy trình, thu thập dữ liệu mới có nhãn và quay lại đầu pipeline.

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

Quy trình huấn luyện ba mô hình gradient boosting (LightGBM, XGBoost và CatBoost) trên tập dữ liệu [Kaggle PS S6E3](https://www.kaggle.com/competitions/playground-series-s6e3) (594.194 dòng), sau đó kết hợp thành ensemble có trọng số được tối ưu cho ROC-AUC. Đây là nhánh tạo ra Champion Model trong pipeline chính.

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

## Production serving và lưu log

Champion Model sau khi được chọn sẽ được đóng gói trong Docker image và chạy phía sau FastAPI. Luồng xử lý production là:

```text
Client → POST /predict → kiểm tra API key và payload
       → preprocessing dùng chung → weighted ensemble
       → prediction result trả về Client
       → prediction log và input được ghi vào PostgreSQL
```

PostgreSQL không chỉ lưu kết quả dự đoán mà còn cung cấp dữ liệu đầu vào cho các bước monitoring. Nhờ đó, prediction serving và monitoring dùng chung một nguồn log có thể truy vết theo request/model.

## Monitoring và điều kiện retraining

Monitoring trong pipeline chính gồm hai nhánh bổ sung cho nhau:

- **Performance Monitoring:** tính Recall, F1 và ROC-AUC khi dữ liệu thực tế đã có nhãn.
- **Data Drift Detection:** Evidently so sánh phân phối dữ liệu production với tập reference và tính drift share/PSI theo các feature.

Một chu kỳ retraining được kích hoạt khi thỏa mãn **một trong các điều kiện** sau:

| Tín hiệu | Điều kiện kích hoạt |
|---|---|
| Data drift | Drift share `≥ 30%` |
| PSI | PSI `> 0.2` trong **2 lần kiểm tra liên tiếp** |
| Recall | Recall `< 0.70` |
| F1-score | F1-score `< 0.70` |

Nếu không có điều kiện nào xảy ra, hệ thống tiếp tục monitoring. Nếu có, Airflow đóng vai trò retraining trigger: thu thập dữ liệu mới có nhãn, chạy lại preprocessing → tuning/CV → huấn luyện ba mô hình → weighted ensemble → MLflow registry → chọn Champion Model mới.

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
| `POST` | `/monitoring/check` | Chạy một lần kiểm tra và tạo yêu cầu retrain nếu vượt ngưỡng |
| `GET` | `/monitoring/status` | Trạng thái lần monitoring gần nhất và retraining job |
| `GET` | `/retraining/status` | Trạng thái retraining hiện tại |
| `PATCH` | `/retraining/{job_id}` | Worker cập nhật `REQUESTED/RUNNING/SUCCEEDED/FAILED` |
| `POST` | `/feedback/{prediction_id}` | Gắn nhãn thực tế để tính Recall/F1 |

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
| Orchestration | Airflow (thiết kế trigger retraining theo điều kiện monitoring) |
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
├── docs/
│   └── mlops-pipeline.png              - Sơ đồ pipeline training, production và monitoring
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

Hướng dẫn triển khai Render đầy đủ và danh sách secrets nằm tại
[`docs/deploy-render.md`](docs/deploy-render.md). Render được cấu hình
`autoDeploy: false`; chỉ GitHub Actions sau khi CI pass mới gọi deploy hook.

### Lịch monitoring production

Airflow DAG [`airflow/dags/churn_ml_pipeline.py`](airflow/dags/churn_ml_pipeline.py)
chạy vào 00:00 UTC ngày đầu tiên mỗi tháng. GitHub workflow
[`monthly-monitoring.yml`](.github/workflows/monthly-monitoring.yml) chỉ là smoke test
thủ công, không chạy lịch production để tránh monitoring bị chạy hai lần.

Thiết lập hai GitHub Actions secrets:

```text
PRODUCTION_API_URL=https://<backend>.onrender.com
PRODUCTION_API_KEY=<API_KEY của backend>
```

Phần test monitoring được tách khỏi API test:

```bash
pytest tests/test_monitoring_rules.py tests/test_monitoring_scenarios.py -v
python utils/generate_monitoring_scenarios.py \
  --output-dir tests/fixtures/generated
```

Các scenario gồm dữ liệu ổn định, dữ liệu drift và dữ liệu có performance xấu.

### Airflow orchestration

DAG [`airflow/dags/churn_ml_pipeline.py`](airflow/dags/churn_ml_pipeline.py) là
workflow production chính: gọi monitoring, chạy retraining khi cần, đánh giá
candidate, promote Champion và gọi Render deploy hook sau khi promote thành công.

Dự án sử dụng **GitHub Actions** để tự động kiểm thử và triển khai.

Pull request vào nhánh `deploy` sẽ chạy test và build Docker. Khi push/merge vào
nhánh `deploy`:

1. Dependency được cài đặt trong môi trường Ubuntu mới.
2. Toàn bộ test pytest được chạy, bao phủ API, monitoring, dataset builder và PSI.
3. Docker image được build để kiểm tra khả năng đóng gói.
4. Render được kích hoạt qua deploy hook sau khi staging smoke test pass.
5. Production smoke test kiểm tra `/health` và `/model-registry` sau khi Render deploy xong.
6. Hoàn tất release API trên Render; dashboard Streamlit được chạy local và gọi API production.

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
     │
     ▼
Render deploy hook
     │
     ▼
Production smoke test
```

## Hướng phát triển

- **Triển khai Kubernetes:** Tự động mở rộng số pod theo chiều ngang cho suy luận có lưu lượng cao.
- **Tự động promote mô hình:** Hoán đổi Champion/Challenger dựa trên ngưỡng ROC-AUC thực tế.
- **Feature store:** Registry feature tập trung để loại bỏ sai lệch giữa huấn luyện và phục vụ.
- **Pipeline retraining:** Hoàn thiện DAG Airflow để thu thập dữ liệu mới có nhãn và tự động huấn luyện lại khi drift hoặc hiệu năng vượt ngưỡng trong pipeline chính.
- **Suy luận bất đồng bộ:** Hàng đợi Celery + Redis cho dự đoán không chặn với throughput cao.
- **Prometheus + Grafana:** Bổ sung thu thập metric, dashboard và cảnh báo cấp production cho sức khỏe API, hiệu năng suy luận và tài nguyên hệ thống.
