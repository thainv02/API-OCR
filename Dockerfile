# syntax=docker/dockerfile:1

# Base image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
# poppler-utils is required for pdf2image
# libgl1-mesa-glx and libglib2.0-0 are often needed for OpenCV/PaddleOCR headless
RUN apt-get update && apt-get install -y \
    poppler-utils \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Expose the port the app runs on
EXPOSE 8001

# Command to run the application
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8001"]
