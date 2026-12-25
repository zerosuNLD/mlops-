# Deploy lên Render và CI/CD

## Kiến trúc triển khai

- **Render Web Service** chạy FastAPI từ [`Dockerfile`](../Dockerfile).
- [`render.yaml`](../render.yaml) khai báo service, health check `/health` và
  `autoDeploy: false`. GitHub Actions là nơi duy nhất kích hoạt production deploy.
- GitHub Actions chạy theo hai lớp:
  1. Pull request vào `deploy`: cài dependency, chạy pytest và build Docker image.
  2. Push vào `deploy`: chạy smoke test staging, gọi Render deploy hook, sau đó
     chờ và smoke test production.
- Mô hình production hiện được load từ thư mục `models/` trong Docker image
  (`MODEL_SOURCE=local`). MLflow vẫn dùng cho tracking/registry trong môi trường
  training; không cần chạy MLflow server trên Render API.

## 1. Chuẩn bị repository

Push các file mới lên GitHub và dùng nhánh `deploy` làm nhánh production:

```bash
git add Dockerfile render.yaml scripts/smoke_test.py .github/workflows/ci.yml docs/deploy-render.md
git commit -m "chore: production Render deployment and CI/CD"
git push origin deploy
```

## 2. Tạo Render service

Trong Render Dashboard:

1. Chọn **New → Blueprint**.
2. Chọn repository và branch `deploy`.
3. Render đọc [`render.yaml`](../render.yaml), build Docker image và dùng `/health`
   làm health check.
4. Điền các biến có `sync: false`:

| Biến | Giá trị |
| --- | --- |
| `API_KEY` | secret dùng bởi `X-API-Key` |
| `DATABASE_URL` | PostgreSQL URL để lưu prediction/feedback |
| `LOCALHOST` | URL frontend được phép gọi API; có thể để trống nếu không cần CORS origin này |

`MODEL_SOURCE=local` và các đường dẫn model đã được khai báo sẵn. Không đưa
`API_KEY`, `DATABASE_URL` hoặc token vào Git.

## 3. Tạo GitHub Actions secrets

Trong **GitHub → Settings → Secrets and variables → Actions**, thêm:

| Secret | Bắt buộc | Mục đích |
| --- | --- | --- |
| `RENDER_DEPLOY_HOOK_URL` | Có | URL deploy hook của Render |
| `PRODUCTION_API_URL` | Có khi push `deploy` | URL Web Service production, ví dụ `https://<service>.onrender.com` |
| `PRODUCTION_API_KEY` | Có khi push `deploy` | Phải trùng `API_KEY` trên Render |
| `STAGING_API_URL` | Khuyến nghị | URL môi trường staging |
| `STAGING_API_KEY` | Khuyến nghị | API key staging |
| `HF_TOKEN` | Có nếu deploy dashboard | Hugging Face User Access Token có quyền `Write` |
| `HF_USERNAME` | Có nếu deploy dashboard | Username Hugging Face của bạn |
| `HF_SPACE_REPO` | Có nếu deploy dashboard | Repository dạng `username/space-name` |

Nếu chưa có staging, pull request vẫn chạy test và build bình thường; staging
smoke test sẽ được bỏ qua. Khi push production, `PRODUCTION_API_URL` và
`PRODUCTION_API_KEY` bắt buộc phải có.

## 4. Deploy dashboard lên Hugging Face Spaces

Tạo một Space mới dạng **Docker** tại Hugging Face. Ví dụ nếu username là
`my-user` và tên Space là `churn-dashboard`, repository sẽ là:

```text
my-user/churn-dashboard
```

Trong Space, thêm secrets:

```text
API_URL=https://mlops-rpjp.onrender.com
API_KEY=<giống API_KEY trên Render>
```

Job `deploy-hf-space` trong GitHub Actions sẽ copy thư mục
[`streamlit_app/`](../streamlit_app/) vào Space và push sau khi CI pass.
Dockerfile của Space chạy Streamlit trên port `7860`.

Link dashboard:

```text
https://huggingface.co/spaces/<username>/<space-name>
```

## 5. Luồng release

```text
feature branch
      │ Pull Request → deploy
      ▼
pytest + Docker build + (staging smoke)
      │ merge/push deploy
      ▼
Render deploy hook
      │ Render build/deploy + /health
      ▼
production smoke: /health + /model-registry
```

`autoDeploy: false` rất quan trọng: Render không tự deploy mỗi lần GitHub push,
tránh việc deploy chạy trước khi CI pass. Chỉ job `deploy-render` sau khi CI
thành công mới gọi hook.

## 5. Kiểm tra sau deploy

```bash
curl https://<service>.onrender.com/health
curl -H "X-API-Key: <API_KEY>" https://<service>.onrender.com/model-registry
curl -X POST https://<service>.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: <API_KEY>' \
  -d '<payload hợp lệ của API>'
```

Nếu deploy fail ở bước model loading, kiểm tra `models/champion` đã tồn tại trong
repository và `MODEL_SOURCE=local`. Nếu API chạy nhưng không ghi được prediction,
kiểm tra `DATABASE_URL` và migration/schema PostgreSQL.

## 6. Giới hạn hiện tại cần biết

- Render Free có cold start; production smoke test retry trong khoảng 3 phút.
- Retraining/Airflow không nên chạy bên trong Web Service Render. Hãy chạy
  Airflow/MLflow ở worker hoặc máy riêng, sau đó commit model artifact đã được
  quality gate hoặc chuyển sang object storage/model registry riêng.
- Với production thực tế, nên tách `staging` và `production` thành hai Render
  services để test smoke không tác động vào service thật.
