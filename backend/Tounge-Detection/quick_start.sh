#!/bin/bash
# Quick start script for Diabetes Detection

echo "=========================================="
echo "Diabetes Detection - Quick Start"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}→ $1${NC}"
}

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed"
    exit 1
fi

print_success "Python 3 is installed: $(python3 --version)"
echo ""

# Step 1: Install dependencies
print_info "Step 1: Installing dependencies..."
pip install -r requirements.txt
if [ $? -eq 0 ]; then
    print_success "Dependencies installed"
else
    print_error "Failed to install dependencies"
    exit 1
fi
echo ""

# Step 2: Verify setup
print_info "Step 2: Verifying setup..."
python3 test_setup.py
if [ $? -eq 0 ]; then
    print_success "Setup verification passed"
else
    print_error "Setup verification failed"
    exit 1
fi
echo ""

# Step 3: Ask user what to do
echo "=========================================="
echo "What would you like to do?"
echo "=========================================="
echo "1. Train the model"
echo "2. Run inference on test set"
echo "3. Test single image prediction"
echo "4. Exit"
echo ""
read -p "Enter your choice (1-4): " choice

case $choice in
    1)
        print_info "Starting training..."
        echo ""
        python3 train.py
        ;;
    2)
        # Check if model exists
        if [ -f "outputs/models/best_model.pth" ]; then
            print_info "Running inference on test set..."
            echo ""
            python3 inference.py --model outputs/models/best_model.pth --mode evaluate
        else
            print_error "Model not found. Please train the model first."
            exit 1
        fi
        ;;
    3)
        # Check if model exists
        if [ -f "outputs/models/best_model.pth" ]; then
            # Find a sample image
            SAMPLE_IMAGE=$(find test/diabetes -name "*.jpg" | head -n 1)
            if [ -z "$SAMPLE_IMAGE" ]; then
                SAMPLE_IMAGE=$(find test/nondiabetes -name "*.jpg" | head -n 1)
            fi
            
            if [ -n "$SAMPLE_IMAGE" ]; then
                print_info "Testing prediction on: $SAMPLE_IMAGE"
                echo ""
                python3 inference.py --model outputs/models/best_model.pth \
                                    --mode single \
                                    --image "$SAMPLE_IMAGE" \
                                    --visualize
            else
                print_error "No test images found"
                exit 1
            fi
        else
            print_error "Model not found. Please train the model first."
            exit 1
        fi
        ;;
    4)
        print_info "Exiting..."
        exit 0
        ;;
    *)
        print_error "Invalid choice"
        exit 1
        ;;
esac

echo ""
print_success "Done!"

