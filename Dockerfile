FROM python:3.13-slim

# Prevent Python from creating bytecode files
ENV PYTHONDONTWRITEBYTECODE=1

# Display Python logs immediately
ENV PYTHONUNBUFFERED=1

WORKDIR /app

ENV PYTHONPATH=/app

# Install Python dependencies first
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY app/ ./app/

# Copy tests for containerized testing
COPY tests/ ./tests/

# Copy project documentation and configuration template
COPY README.md ./
COPY .env.example ./

# Start the application
CMD ["python", "-m", "app.main"]
