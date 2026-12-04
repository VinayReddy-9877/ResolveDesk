FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV SUPPORT_MODEL=demo

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY support ./support
COPY app.py .

RUN mkdir -p data artifacts

EXPOSE 8000

CMD ["uvicorn", "support.api:app", "--host", "0.0.0.0", "--port", "8000"]

