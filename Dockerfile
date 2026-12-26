# Retail demand forecasting: dashboard + API in one image.
# Code is baked into the image; data, models and results are mounted at run time
# (see docker-compose.yml), so the image stays small and no dataset is redistributed.
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY app ./app
COPY src ./src

EXPOSE 8501 8000
# Default: the dashboard. docker-compose overrides this for the API service.
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
