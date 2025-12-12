#!/bin/bash
# Deployment script for Diabetes Detection API

# Configuration
SERVER_USER="ubuntu"
SERVER_IP="104.171.202.51"
SERVER_DIR="~/diabetes-detection"
PORT=8000

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

echo ""
echo "=========================================="
echo "  Diabetes Detection API - Deployment"
echo "=========================================="
echo ""

# Check if model exists
if [ ! -f "outputs/models/best_model.pth" ]; then
    print_error "Model not found: outputs/models/best_model.pth"
    print_info "Please train the model first: python train.py"
    exit 1
fi

print_success "Model found: outputs/models/best_model.pth"

# Test SSH connection
print_info "Testing SSH connection to $SERVER_IP..."
if ssh -o ConnectTimeout=5 -o BatchMode=yes $SERVER_USER@$SERVER_IP exit &>/dev/null; then
    print_success "SSH connection successful"
else
    print_error "Cannot connect to server"
    print_info "Please check your SSH credentials and try again"
    exit 1
fi

# Create remote directory
print_info "Creating remote directory..."
ssh $SERVER_USER@$SERVER_IP "mkdir -p $SERVER_DIR/outputs/models"
print_success "Remote directory created"

# Copy files to server
print_info "Copying files to server..."

FILES_TO_COPY=(
    "config.py"
    "dataset.py"
    "model.py"
    "serve.py"
    "utils.py"
    "requirements.txt"
)

for file in "${FILES_TO_COPY[@]}"; do
    if [ -f "$file" ]; then
        scp "$file" $SERVER_USER@$SERVER_IP:$SERVER_DIR/ &>/dev/null
        if [ $? -eq 0 ]; then
            print_success "  Copied $file"
        else
            print_error "  Failed to copy $file"
        fi
    else
        print_warning "  Skipping $file (not found)"
    fi
done

# Copy model
print_info "Copying model (this may take a while)..."
scp outputs/models/best_model.pth $SERVER_USER@$SERVER_IP:$SERVER_DIR/outputs/models/ &>/dev/null
if [ $? -eq 0 ]; then
    print_success "Model copied successfully"
else
    print_error "Failed to copy model"
    exit 1
fi

# Setup virtual environment and install dependencies
print_info "Setting up Python environment on server..."
ssh $SERVER_USER@$SERVER_IP << 'EOF'
cd ~/diabetes-detection

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Installing Python..."
    sudo apt update
    sudo apt install -y python3 python3-pip python3-venv
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install dependencies
source venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

echo "Python environment setup complete"
EOF

if [ $? -eq 0 ]; then
    print_success "Python environment configured"
else
    print_error "Failed to setup Python environment"
    exit 1
fi

# Create systemd service
print_info "Setting up systemd service..."
ssh $SERVER_USER@$SERVER_IP << EOF
sudo tee /etc/systemd/system/diabetes-api.service > /dev/null << 'SERVICE'
[Unit]
Description=Diabetes Detection API
After=network.target

[Service]
Type=simple
User=$SERVER_USER
WorkingDirectory=/home/$SERVER_USER/diabetes-detection
Environment="PATH=/home/$SERVER_USER/diabetes-detection/venv/bin"
ExecStart=/home/$SERVER_USER/diabetes-detection/venv/bin/python serve.py --host 0.0.0.0 --port $PORT
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
SERVICE

# Reload systemd
sudo systemctl daemon-reload

# Enable service
sudo systemctl enable diabetes-api

# Restart service
sudo systemctl restart diabetes-api

# Check status
sleep 2
sudo systemctl is-active --quiet diabetes-api
EOF

if [ $? -eq 0 ]; then
    print_success "Service configured and started"
else
    print_warning "Service may have issues, checking status..."
fi

# Configure firewall
print_info "Configuring firewall..."
ssh $SERVER_USER@$SERVER_IP << EOF
# Check if ufw is installed
if command -v ufw &> /dev/null; then
    sudo ufw allow $PORT/tcp
    echo "Firewall configured"
else
    echo "UFW not installed, skipping firewall configuration"
fi
EOF

# Test deployment
print_info "Testing deployment..."
sleep 3

response=$(curl -s -o /dev/null -w "%{http_code}" http://$SERVER_IP:$PORT/health 2>/dev/null)

if [ "$response" = "200" ]; then
    print_success "API is responding correctly"
else
    print_warning "API health check returned: $response"
    print_info "Check logs with: ssh $SERVER_USER@$SERVER_IP 'sudo journalctl -u diabetes-api -n 50'"
fi

echo ""
echo "=========================================="
echo "  Deployment Complete!"
echo "=========================================="
echo ""
echo "API Information:"
echo "  URL: http://$SERVER_IP:$PORT"
echo "  Health Check: curl http://$SERVER_IP:$PORT/health"
echo "  API Info: curl http://$SERVER_IP:$PORT/info"
echo ""
echo "Test the API:"
echo "  python request.py --url http://$SERVER_IP:$PORT --health"
echo "  python request.py --url http://$SERVER_IP:$PORT --image test/diabetes/r_d_(173).jpg"
echo ""
echo "Server Management:"
echo "  View logs: ssh $SERVER_USER@$SERVER_IP 'sudo journalctl -u diabetes-api -f'"
echo "  Restart: ssh $SERVER_USER@$SERVER_IP 'sudo systemctl restart diabetes-api'"
echo "  Status: ssh $SERVER_USER@$SERVER_IP 'sudo systemctl status diabetes-api'"
echo ""
echo "=========================================="

