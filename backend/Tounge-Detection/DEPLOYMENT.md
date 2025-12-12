# Deployment Guide - Diabetes Detection API

This guide explains how to deploy the Diabetes Detection model as a REST API on a remote server.

## Server Information

- **IP Address**: 104.171.202.51
- **Port**: 8000
- **SSH User**: ubuntu
- **SSH Command**: `ssh ubuntu@104.171.202.51`

## Prerequisites

- Trained model (`best_model.pth`)
- Python 3.8+
- SSH access to the server

## Deployment Steps

### 1. Connect to Server

```bash
ssh ubuntu@104.171.202.51
```

### 2. Setup Server Environment

```bash
# Update system packages
sudo apt update
sudo apt upgrade -y

# Install Python and pip
sudo apt install python3 python3-pip python3-venv -y

# Create project directory
mkdir -p ~/diabetes-detection
cd ~/diabetes-detection
```

### 3. Transfer Files to Server

From your local machine:

```bash
# Copy the entire project (excluding datasets)
scp -r config.py dataset.py model.py serve.py requirements.txt \
    ubuntu@104.171.202.51:~/diabetes-detection/

# Copy the trained model
scp outputs/models/best_model.pth \
    ubuntu@104.171.202.51:~/diabetes-detection/best_model.pth

# Copy utils.py
scp utils.py ubuntu@104.171.202.51:~/diabetes-detection/
```

Or use rsync for easier transfer:

```bash
rsync -avz --exclude='train/' --exclude='valid/' --exclude='test/' \
    --exclude='outputs/' --exclude='__pycache__/' \
    /Users/jishu/Documents/Inter_IIT_Jilo/Diabetes-detection/ \
    ubuntu@104.171.202.51:~/diabetes-detection/

# Then copy just the model
scp outputs/models/best_model.pth \
    ubuntu@104.171.202.51:~/diabetes-detection/
```

### 4. Install Dependencies on Server

```bash
# SSH back into server
ssh ubuntu@104.171.202.51

cd ~/diabetes-detection

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Create Output Directories

```bash
mkdir -p outputs/models
mv best_model.pth outputs/models/
```

### 6. Test the Server Locally

```bash
# Test if server starts
python serve.py --port 8000
```

Press `Ctrl+C` to stop the test server.

### 7. Run Server with Screen (Persistent Session)

```bash
# Install screen if not available
sudo apt install screen -y

# Start a new screen session
screen -S diabetes-api

# Run the server
python serve.py --host 0.0.0.0 --port 8000

# Detach from screen: Press Ctrl+A, then D
# To reattach: screen -r diabetes-api
# To list sessions: screen -ls
```

### 8. Run Server with Systemd (Production)

Create a systemd service file:

```bash
sudo nano /etc/systemd/system/diabetes-api.service
```

Add the following content:

```ini
[Unit]
Description=Diabetes Detection API
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/diabetes-detection
Environment="PATH=/home/ubuntu/diabetes-detection/venv/bin"
ExecStart=/home/ubuntu/diabetes-detection/venv/bin/python serve.py --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable diabetes-api
sudo systemctl start diabetes-api

# Check status
sudo systemctl status diabetes-api

# View logs
sudo journalctl -u diabetes-api -f
```

### 9. Configure Firewall

```bash
# Allow traffic on port 8000
sudo ufw allow 8000/tcp

# Check firewall status
sudo ufw status
```

### 10. Test the Deployment

From your local machine:

```bash
# Health check
curl http://104.171.202.51:8000/health

# Get model info
curl http://104.171.202.51:8000/info
```

## Using the API

### From Local Machine

#### Test with request.py

```bash
# Health check
python request.py --url http://104.171.202.51:8000 --health

# Get model info
python request.py --url http://104.171.202.51:8000 --info

# Predict single image
python request.py --url http://104.171.202.51:8000 \
                  --image test/diabetes/r_d_(173).jpg

# Predict multiple images
python request.py --url http://104.171.202.51:8000 \
                  --images test/diabetes/*.jpg

# Predict from directory
python request.py --url http://104.171.202.51:8000 \
                  --dir test/diabetes/

# Save results to file
python request.py --url http://104.171.202.51:8000 \
                  --image test/diabetes/r_d_(173).jpg \
                  --output results.json
```

#### Test with curl

```bash
# Health check
curl http://104.171.202.51:8000/health

# Model info
curl http://104.171.202.51:8000/info

# Predict
curl -X POST \
  -F "file=@test/diabetes/r_d_(173).jpg" \
  http://104.171.202.51:8000/predict
```

#### Test with Python requests

```python
import requests

# Predict
with open('test/diabetes/r_d_(173).jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post(
        'http://104.171.202.51:8000/predict',
        files=files
    )
    print(response.json())
```

## API Endpoints

### GET /
Root endpoint with API information

### GET /health
Health check endpoint

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda"
}
```

### GET /info
Get model information

**Response:**
```json
{
  "architecture": "mobilenetv2_100",
  "image_size": [224, 224],
  "num_classes": 2,
  "class_names": ["Non-Diabetic", "Diabetic"],
  "total_parameters": 3504394,
  "trainable_parameters": 524546,
  "device": "cuda"
}
```

### POST /predict
Predict diabetes for a single image

**Request:**
- Content-Type: multipart/form-data
- Field: `file` (image file)

**Response:**
```json
{
  "prediction": 1,
  "class_name": "Diabetic",
  "confidence": 95.42,
  "probabilities": {
    "Non-Diabetic": 4.58,
    "Diabetic": 95.42
  },
  "filename": "r_d_(173).jpg",
  "image_size": "640x480"
}
```

### POST /predict_batch
Predict diabetes for multiple images

**Request:**
- Content-Type: multipart/form-data
- Field: `files` (multiple image files)

**Response:**
```json
{
  "results": [
    {
      "prediction": 1,
      "class_name": "Diabetic",
      "confidence": 95.42,
      "probabilities": {
        "Non-Diabetic": 4.58,
        "Diabetic": 95.42
      },
      "filename": "r_d_(173).jpg",
      "image_size": "640x480"
    }
  ],
  "total": 1
}
```

## Monitoring

### View Logs

```bash
# Systemd service logs
sudo journalctl -u diabetes-api -f

# Screen session
screen -r diabetes-api
```

### Check Service Status

```bash
sudo systemctl status diabetes-api
```

### Restart Service

```bash
sudo systemctl restart diabetes-api
```

### Stop Service

```bash
sudo systemctl stop diabetes-api
```

## Updating the Model

```bash
# Copy new model to server
scp outputs/models/best_model.pth \
    ubuntu@104.171.202.51:~/diabetes-detection/outputs/models/

# SSH to server
ssh ubuntu@104.171.202.51

# Restart the service
sudo systemctl restart diabetes-api
```

## Troubleshooting

### Port Already in Use

```bash
# Find process using port 8000
sudo lsof -i :8000

# Kill the process
sudo kill -9 <PID>
```

### Permission Issues

```bash
# Fix ownership
sudo chown -R ubuntu:ubuntu ~/diabetes-detection

# Fix permissions
chmod +x ~/diabetes-detection/*.py
```

### Module Not Found

```bash
# Make sure virtual environment is activated
source ~/diabetes-detection/venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

### CUDA Issues

If CUDA is not available on the server, the model will automatically fall back to CPU. No changes needed.

## Performance Optimization

### Use Gunicorn (Production)

```bash
pip install gunicorn

# Run with multiple workers
gunicorn serve:app \
    --workers 4 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000
```

Update systemd service to use gunicorn:

```ini
ExecStart=/home/ubuntu/diabetes-detection/venv/bin/gunicorn serve:app \
    --workers 4 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000
```

### Use Nginx as Reverse Proxy

```bash
sudo apt install nginx -y

sudo nano /etc/nginx/sites-available/diabetes-api
```

Add:

```nginx
server {
    listen 80;
    server_name 104.171.202.51;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

Enable and restart:

```bash
sudo ln -s /etc/nginx/sites-available/diabetes-api /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

## Security Considerations

1. **Use HTTPS**: Set up SSL/TLS with Let's Encrypt
2. **Add Authentication**: Implement API keys or OAuth
3. **Rate Limiting**: Prevent abuse
4. **Input Validation**: Already implemented
5. **Firewall**: Only allow necessary ports

## Backup and Recovery

```bash
# Backup model
scp ubuntu@104.171.202.51:~/diabetes-detection/outputs/models/best_model.pth \
    ./backup/

# Backup code
rsync -avz ubuntu@104.171.202.51:~/diabetes-detection/ \
    ./backup/diabetes-detection/
```

## Support

For issues or questions:
- Check logs: `sudo journalctl -u diabetes-api`
- Test locally: `python serve.py`
- Check connectivity: `curl http://104.171.202.51:8000/health`

