# SentimentServe - Production ML Deployment Learning Project

🚀 A hands-on learning project that teaches you how to take a trained ML model from notebook to production-ready API.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## What You'll Learn

This project covers the complete ML deployment lifecycle:

| Phase | Skill | Implementation |
|-------|-------|----------------|
| 📦 **Packaging** | Model serialization, versioning, metadata | `train_model.py`, `src/model/` |
| 🌐 **API Development** | FastAPI, schemas, error handling | `src/api/` |
| 🧪 **Testing** | Unit, integration, load testing | `tests/` |
| 📊 **Monitoring** | Prometheus metrics, Grafana dashboards | `src/monitoring/`, `dashboards/` |
| 🐳 **DevOps** | Docker, CI/CD, Render deployment | `Dockerfile`, `.github/workflows/` |

## Quick Start

### Prerequisites

- Python 3.11+
- Docker (optional, for containerized development)

### Local Development

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 2. Install dependencies
pip install -r requirements-dev.txt

# 3. Train the model
python train_model.py

# 4. Run the API
uvicorn src.api.main:app --reload

# 5. Visit http://localhost:8000/docs
```

### Docker Development (with Monitoring)

```bash
# Build and start all services
docker-compose up --build

# Access:
# - API: http://localhost:8000
# - Prometheus: http://localhost:9090
# - Grafana: http://localhost:3000 (admin/admin)
```

## Project Structure

```
Production ML/
├── src/
│   ├── api/                    # FastAPI application
│   │   ├── main.py             # App factory & middleware
│   │   ├── dependencies.py     # Dependency injection
│   │   ├── routes/
│   │   │   ├── predict.py      # Prediction endpoints
│   │   │   └── health.py       # Health probes
│   │   └── schemas/
│   │       ├── requests.py     # Input validation
│   │       └── responses.py    # Output schemas
│   ├── model/                  # ML model handling
│   │   ├── model_loader.py     # Safe model loading
│   │   └── predictor.py        # Inference interface
│   └── monitoring/             # Observability
│       ├── logger.py           # Structured logging
│       ├── metrics.py          # Prometheus metrics
│       └── drift.py            # Drift detection
├── models/                     # Saved models
├── tests/                      # Test suite
│   ├── unit/                   # Unit tests
│   ├── integration/            # API tests
│   └── load/                   # Load tests
├── config/                     # Configuration
├── dashboards/                 # Grafana dashboards
├── monitoring/                 # Prometheus config
├── .github/workflows/          # CI/CD
├── train_model.py              # Model training
├── Dockerfile                  # Container build
├── docker-compose.yml          # Local stack
├── render.yaml                 # Render deployment
└── requirements.txt            # Dependencies
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/predict` | POST | Single prediction |
| `/api/v1/predict/batch` | POST | Batch predictions (up to 100) |
| `/api/v1/model/info` | GET | Model metadata |
| `/api/v1/model/drift` | GET | Drift statistics |
| `/health` | GET | Liveness probe |
| `/ready` | GET | Readiness probe |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Swagger UI |

### Example Request

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely love this product!"}'
```

### Example Response

```json
{
  "text": "I absolutely love this product!",
  "sentiment": "positive",
  "confidence": 0.92,
  "probabilities": {
    "positive": 0.92,
    "negative": 0.03,
    "neutral": 0.05
  }
}
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html

# Load testing
locust -f tests/load/locustfile.py --host=http://localhost:8000
```

## Key Concepts Explained

### 1. Model Packaging (`train_model.py`)

The model is saved with metadata for reproducibility:
- **model.joblib**: The serialized scikit-learn pipeline
- **metadata.json**: Version, training date, metrics, classes

### 2. Health Probes (`routes/health.py`)

Kubernetes-style probes for container orchestration:
- **Liveness (`/health`)**: Is the process running?
- **Readiness (`/ready`)**: Is the model loaded and ready for traffic?

### 3. Metrics (`monitoring/metrics.py`)

Prometheus metrics for observability:
- `prediction_latency_seconds`: How long predictions take
- `predictions_total`: Count by sentiment class
- `prediction_confidence`: Distribution of confidence scores
- `errors_total`: Error counts by type

### 4. Drift Detection (`monitoring/drift.py`)

Basic monitoring for model drift:
- Tracks prediction distribution over a sliding window
- Compares to baseline distribution
- Alerts when distribution shifts significantly

## Deployment

### Option 1: Vercel (Recommended - Serverless)

1. Install Vercel CLI: `npm i -g vercel`
2. Login: `vercel login`
3. Deploy: `vercel --prod`

Or connect your GitHub repo at [vercel.com](https://vercel.com) for automatic deployments!

> **Note**: The model is trained during the build step automatically.

### Option 2: Render (Traditional Server)

1. Push code to GitHub
2. Connect repo to Render
3. Create new **Web Service**
4. Use `render.yaml` blueprint OR configure manually:
   - Build: `pip install -r requirements.txt && python train_model.py`
   - Start: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`
   - Health Check: `/health`

## Learning Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Prometheus Best Practices](https://prometheus.io/docs/practices/naming/)
- [Docker Python Best Practices](https://docs.docker.com/develop/develop-images/dockerfile_best-practices/)
- [ML Ops Principles](https://ml-ops.org/)

## License

MIT License - feel free to use this for learning!

---

Built with ❤️ for learning production ML deployment
