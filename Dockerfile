# Use an official Python image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies (needed for some math libraries)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first to cache the installation step
COPY requirements.txt .

# Install PyTorch (CPU version is smaller and easier for Docker)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy the rest of your code
COPY . .

# Default command: keep the container alive
CMD ["bash"]