# Use the official Python 3.11 slim image for a smaller footprint
FROM python:3.11-slim

# Install system dependencies required by OpenCV and MediaPipe
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy the requirements file
COPY requirements.txt .

# Crucial for Render: Install CPU-only PyTorch first to save disk space and RAM
RUN pip install torch==2.3.1+cpu torchvision==0.18.1+cpu --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the requirements
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Ensure necessary directories exist
RUN mkdir -p uploads output

# Expose the port (Render provides the PORT environment variable)
EXPOSE 5000

# Start the application
CMD ["python", "app.py"]
