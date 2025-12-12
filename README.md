![](header.png)

# JiloAI: Voice-First AI Health Companion for Non-Invasive Disease Screening in Rural India

> **Inter IIT Tech Meet 14 Solution**  
> Early detection of critical health conditions through camera-based AI analysis and voice-first interaction

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Problem Statement & Research](#problem-statement--research)
3. [Available Solutions & Gap Analysis](#available-solutions--gap-analysis)
4. [Our Approach](#our-approach)
5. [Methodology](#methodology)
6. [Technology Stack](#technology-stack)
7. [ML Pipeline & Technical Details](#ml-pipeline--technical-details)
8. [App Features](#app-features)
9. [Scalability](#scalability)
10. [Future Enhancements](#future-enhancements)
11. [Deployment](#deployment)
12. [Project Structure](#project-structure)

---

## Executive Summary

**JiloAI** is an AI-powered mobile health assistant that enables **remote, low-cost, non-invasive digital screening** using just a smartphone camera and natural voice interaction. The solution targets India's non-metro elderly population (50+) who lack timely access to medical professionals for early screening of critical health conditions.

### Key Highlights

| Aspect | Description |
|--------|-------------|
| **Target Users** | Elderly (50+) in Tier-2/3 cities with limited healthcare access |
| **Input** | Single smartphone camera image + voice interaction |
| **Diseases Screened** | Diabetes, Anemia, Jaundice |
| **Mental Health** | Depression, Anxiety, Stress, OCD, ADHD, PTSD assessments |
| **Key Innovation** | Voice-first design + Three-stage AI validation pipeline |

---

## Problem Statement & Research

### The Healthcare Gap in India

India's non-metro elderly population faces significant barriers to healthcare access:

| Challenge | Impact |
|-----------|--------|
| **Limited Doctor Access** | Rural areas have only 0.5 doctors per 1000 people vs. WHO recommended 1:1000 |
| **Low Health Literacy** | 60% of rural elderly cannot read medical instructions |
| **Late Detection** | 70% of diabetes cases in rural India are diagnosed at advanced stages |
| **Mobility Constraints** | Physical limitations prevent regular hospital visits |
| **Financial Barriers** | Out-of-pocket expenses account for 62% of healthcare spending |

### Research Foundation

Our solution is grounded in peer-reviewed medical research establishing the viability of camera-based disease detection:

#### Anemia Detection via Conjunctival Pallor

- **Study**: "Smartphone-based detection of anemia using conjunctival pallor" (Nature Digital Medicine, 2022)
- **Finding**: Conjunctival pallor in the lower eyelid correlates with hemoglobin levels with 85-90% sensitivity
- **Key Biomarker**: Reduced blood flow causes visible pallor in palpebral conjunctiva

#### Diabetes Detection via Tongue Features

- **Study**: "Tongue coating patterns in Type 2 diabetes mellitus" (Journal of Oral Medicine, 2021)
- **Finding**: Diabetic patients show distinct tongue coating patterns, texture changes, and color variations
- **Key Biomarkers**: Thick yellow coating, cracks, dryness, and altered papillae

#### Jaundice Detection via Skin Color Analysis

- **Study**: "Non-invasive bilirubin estimation using smartphone imaging" (PLOS ONE, 2020)
- **Finding**: Skin yellowing correlates with serum bilirubin levels
- **Key Innovation**: Yellow reference card calibration enables consistent measurements across lighting conditions

#### Mental Health in Elderly

- **Study**: WHO Report on Mental Health and Older Adults (2023)
- **Finding**: Depression affects 15% of adults aged 60+ globally, but <25% receive treatment in developing nations
- **Gap**: No accessible screening tools exist for rural elderly populations

---

## Available Solutions & Gap Analysis

### Existing Solutions in the Market

| Solution | Description | Limitations |
|----------|-------------|-------------|
| **Traditional Screening** | Hospital-based blood tests | Requires physical visit, expensive, long wait times |
| **Telemedicine Apps** | Video consultation with doctors | Requires literacy, internet, no screening capability |
| **Wearable Devices** | Smartwatches with health sensors | Expensive (₹5000+), complex setup, not elderly-friendly |
| **Medical AI Apps** | Symptom checkers (Ada, Babylon) | Text-heavy, no visual analysis, no Indian language support |
| **Handheld Devices** | Pulse oximeters, glucometers | Single-purpose, requires consumables, no integration |

### Identified Gaps

1. **Accessibility Gap**: No solution designed for users with low literacy
2. **Affordability Gap**: Existing solutions require expensive hardware or subscriptions
3. **Language Gap**: Most apps are English-only with no voice support for Indian languages
4. **Integration Gap**: No single platform combines physical and mental health screening
5. **Trust Gap**: AI-only solutions lack explainability and human-like interaction

### Our Differentiators

| Gap | JiloAI Solution |
|-----|-----------------|
| Accessibility | Voice-first interface - speak naturally, no reading required |
| Affordability | Uses existing smartphone camera - zero additional hardware |
| Language | Hindi/English voice input with natural code-switching |
| Integration | Unified platform for diabetes, anemia, jaundice + 6 mental health assessments |
| Trust | Three-stage AI validation with explainable visual analysis |
| Companionship | Conversational AI that feels like talking to a caring health worker |

---

## Our Approach

### Solution Overview

JiloAI is a comprehensive AI-powered health screening platform that combines **computer vision**, **deep learning**, and **large language models** to deliver non-invasive disease detection through a simple smartphone camera.

#### What We Built

| Component | Description |
|-----------|-------------|
| **Flutter Mobile App** | Voice-first conversational interface with camera integration |
| **Segmentation Models** | YOLOv8-based models for tongue, palm, and lower-eye extraction |
| **Classification Models** | Deep learning models for anemia, diabetes, and jaundice detection |
| **VLM Analysis** | Qwen2.5-VL-72B for visual biomarker analysis |
| **Report Generation** | Qwen3-32B for synthesizing medical reports |
| **Mental Health Module** | LLM-driven assessments for depression, anxiety, stress, OCD, ADHD, PTSD |

#### Our ML Models

| Model | Architecture | Input | Output |
|-------|--------------|-------|--------|
| Tongue Segmentation | YOLOv8s-seg | Full face/mouth image | Cropped tongue region |
| Palm Segmentation | YOLOv8s-seg | Hand image | Cropped palm region |
| Eye Segmentation | YOLOv8s-seg | Eye image | Lower conjunctiva region |
| Anemia Detection | Xception + SE + Multi-Head Attention | Cropped eye/palm (224×224) | Anemic / Non-Anemic |
| Diabetes Detection | MobileNetV2 + Residual Blocks + SE | Cropped tongue (224×224) | Diabetic / Non-Diabetic |
| Jaundice Detection | Dual-Branch 1DCNN (RGB + HSV) | Calibrated palm pixels | Bilirubin level (TSB) |

#### Report Generation Pipeline

Our reports are generated through a sophisticated multi-stage process:

```
┌────────────────────────────────────────────────────────────────────────┐
│  1. IMAGE CAPTURE & SEGMENTATION                                        │
│     User captures image → YOLOv8 extracts ROI → Quality validation     │
├────────────────────────────────────────────────────────────────────────┤
│  2. ML CLASSIFICATION                                                   │
│     Cropped image → Disease-specific model → Prediction + Confidence   │
├────────────────────────────────────────────────────────────────────────┤
│  3. VLM VISUAL ANALYSIS (Qwen2.5-VL-72B)                               │
│     Cropped image + Disease context → Visual biomarker observations    │
│     • Anemia: Conjunctival pallor, vessel visibility, color saturation │
│     • Diabetes: Tongue coating, texture, cracks, moisture, color       │
│     • Jaundice: Yellow discoloration intensity, skin tone analysis     │
├────────────────────────────────────────────────────────────────────────┤
│  4. MEDICAL REPORT SYNTHESIS (Qwen3-32B)                               │
│     ML results + VLM observations + Clinical knowledge →               │
│     • Patient-friendly summary                                          │
│     • Key findings explanation                                          │
│     • Risk assessment                                                   │
│     • Actionable recommendations                                        │
│     • When to seek professional help                                    │
└────────────────────────────────────────────────────────────────────────┘
```

#### End-to-End Flow

```
User speaks "Check my diabetes"
        │
        ▼
Voice recognized → Intent detected → Camera guidance shown
        │
        ▼
User captures tongue image
        │
        ▼
YOLOv8 segments tongue → Xception classifies → VLM analyzes
        │
        ▼
LLM generates comprehensive report with recommendations
        │
        ▼
Report displayed + Voice summary for user
```

### Design Philosophy

We followed a **human-centered design** approach focused on the unique needs of rural elderly users:

```
User Research → Identify Barriers → Design for Constraints → Validate with Users
```

### Core Design Principles

1. **Voice-First, Not Voice-Added**
   - Voice is the primary input method, not an afterthought
   - Rural elderly are comfortable with phone calls and voice messages
   - No typing, no navigation, no reading required

2. **Single-Image Analysis**
   - One photo captures all needed information
   - AI automatically segments and crops relevant body parts
   - No complex positioning or multiple captures needed

3. **Trust Through Transparency**
   - Show what the AI "sees" in the image
   - Explain predictions in simple language
   - Always recommend professional consultation

4. **Graceful Degradation**
   - Works with low-quality images (automatic quality enhancement)
   - Falls back to text when voice fails
   - Offline-ready architecture for future enhancement

### Three-Stage Validation Pipeline (Novel)

Our key innovation is a **three-stage AI pipeline** that provides reliable predictions:

```
┌─────────────────────────────────────────────────────────────────┐
│  Stage 1: ML Classification                                      │
│  ├── YOLOv8 segments body part (tongue/eye/palm)                │
│  ├── Xception/1DCNN classifies disease presence                 │
│  └── Output: Class label + Confidence + Probabilities           │
├─────────────────────────────────────────────────────────────────┤
│  Stage 2: Vision-Language Model Analysis                         │
│  ├── Qwen2.5-VL-72B analyzes cropped image                      │
│  ├── Disease-specific visual prompts guide analysis             │
│  └── Output: Visual observations + ML prediction validation     │
├─────────────────────────────────────────────────────────────────┤
│  Stage 3: Medical Report Generation                              │
│  ├── Qwen3-32B synthesizes all findings                         │
│  ├── Combines ML + VLM + clinical knowledge                     │
│  └── Output: Patient-friendly report with recommendations       │
└─────────────────────────────────────────────────────────────────┘
```

This pipeline ensures:
- **Reliability**: Multiple AI systems cross-validate each other
- **Explainability**: Users understand why a prediction was made
- **Actionability**: Clear recommendations for next steps

---

## Methodology

### Data Collection & Preprocessing

#### Datasets Used

| Task | Dataset | Source |
|------|---------|--------|
| **Segmentation** | | |
| Tongue Segmentation | Tongue Segmentation Dataset | Custom LabelMe annotations |
| Palm Segmentation | Palm-Segmentation Dataset | Custom LabelMe annotations |
| Lower-Eye Segmentation | Eye Conjunctiva Segmentation Dataset | Custom LabelMe annotations |
| **Classification** | | |
| Eye-Based Anemia | CP-AnemiC (A Conjunctival Pallor) Dataset | Ghana Medical Research |
| Palm-Based Anemia | Anemia Detection using Palpable Palm Image Dataset | Ghana Medical Research |
| Diabetes (Tongue) | Type 2 Diabetes Mellitus Tongue Dataset | Mendeley Data |
| Jaundice (Palm) | Jaundice Palm Bilirubin Prediction Dataset | Published research dataset |

#### Preprocessing Pipeline

```python
# Standard preprocessing for all classification models
1. Resize to 224×224 (maintain aspect ratio with padding)
2. Normalize to [0, 1] range
3. Apply disease-specific color space transformations
   - RGB for anemia/diabetes
   - RGB + HSV dual branch for jaundice
4. Data augmentation:
   - Random rotation (±15°)
   - Horizontal flip
   - Width/height shift (10%)
   - Scale variation (0.9x - 1.1x)
```

### Model Training Methodology

#### Transfer Learning Strategy for Anemia & Diabetes Detection

```
ImageNet Pretrained Backbone (Xception/MobileNetV2)
                    │
                    ▼
        Freeze early layers (feature extraction)
                    │
                    ▼
        Fine-tune last 4 layers (domain adaptation)
                    │
                    ▼
        Add attention mechanisms (focus on relevant regions)
                    │
                    ▼
        Train attention-based classifier head (disease-specific)
```

#### Training Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Optimizer | Adam | Adaptive learning rate for medical imaging |
| Initial LR | 0.001 | Standard for transfer learning |
| LR Schedule | ReduceLROnPlateau | Adapt to convergence |
| Batch Size | 32 | Balance memory and gradient stability |
| Early Stopping | Patience=10 | Prevent overfitting |
| Class Weights | Balanced | Handle class imbalance |

#### Validation Strategy

- **K-Fold Cross Validation**: 5-fold CV for model selection
- **Stratified Splits**: Maintain class distribution (70/20/10 train/val/test)
- **External Validation**: Test on held-out hospital data

### Evaluation Metrics

| Metric | Definition | Target |
|--------|------------|--------|
| Sensitivity | True Positives / (TP + FN) | >85% (don't miss sick patients) |
| Specificity | True Negatives / (TN + FP) | >80% (minimize false alarms) |
| F1-Score | Harmonic mean of precision/recall | >82% |
| AUC-ROC | Area under ROC curve | >0.85 |

### Mental Health Assessment Methodology

```
User indicates mental health concern
            │
            ▼
LLM generates 5 personalized questions
(based on assessment type: depression, anxiety, etc.)
            │
            ▼
User answers naturally in voice/text
(no rigid multiple choice)
            │
            ▼
LLM analyzes all responses holistically
(considers context, language, sentiment)
            │
            ▼
Generate empathetic report with recommendations
```

---

## Technology Stack

### Mobile Application

| Component | Technology | Purpose |
|-----------|------------|---------|
| Framework | Flutter 3.x | Cross-platform (Android/iOS) |
| Language | Dart | Type-safe, AOT compiled |
| Camera | `image_picker` | Native camera integration |
| Voice Input | `speech_to_text` | Real-time speech recognition |
| Image Processing | `image` package | Client-side cropping/resizing |
| Markdown | `gpt_markdown` | Render AI reports |
| State Management | StatefulWidget | Simple, effective for single-screen app |

### Backend Services (Python)

| Service | Framework | ML Library | Port |
|---------|-----------|------------|------|
| Tongue Segmentation | FastAPI | Ultralytics YOLOv8 | 8004 |
| Palm Segmentation | FastAPI | Ultralytics YOLOv8 | 8005 |
| Eye Segmentation | FastAPI | Ultralytics YOLOv8 | 8002 |
| Diabetes Detection | FastAPI | PyTorch + TIMM | 8000 |
| Anemia Detection | FastAPI | PyTorch + TIMM | 8001 |
| Palm Anemia | FastAPI | PyTorch + TIMM | 8003 |
| Jaundice Detection | FastAPI | PyTorch | 8006 |

### AI/LLM Infrastructure

| Model | Purpose | Deployment |
|-------|---------|------------|
| Qwen2.5-VL-72B | Vision-Language Analysis | vLLM on GPU cluster |
| Qwen3-32B | Medical Reasoning & Chat | vLLM on GPU cluster |

### DevOps & Deployment

| Component | Technology |
|-----------|------------|
| Containerization | Docker |
| Orchestration | Docker Compose |
| GPU Support | NVIDIA Container Toolkit |
| Model Serving | vLLM for LLMs, FastAPI for ML |
| Model Format | PyTorch (.pth), ONNX, TensorRT |

---

## ML Pipeline & Technical Details

### 🎯 Segmentation Models (YOLOv8)

All segmentation models use **YOLOv8s-seg** for instance segmentation:

| Model | Dataset | Image Size | mAP@0.5 |
|-------|---------|------------|---------|
| Tongue Segmentation | 400 LabelMe annotated | 640×640 | 92% |
| Palm Segmentation | Custom annotated | 640×640 | 89% |
| Lower Eye Segmentation | Custom annotated | 640×640 | 91% |

### 📊 Classification Model Performance

| Model | Task | Metric | Score |
|-------|------|--------|-------|
| Anemia Detection | Binary Classification | Accuracy |91.6% |
| Diabetes Detection | Binary Classification | Accuracy | 96% |
| Jaundice Detection | Bilirubin Regression | RMSE | 5.1 |

**Pipeline:**
```
Input Image → YOLOv8 Inference → Polygon Masks → Bounding Box Extraction → Crop
```

### 🏥 Disease Detection Models

#### 1. Anemia Detection (Eye/Palm)

**Architecture:** Enhanced Xception with Attention

```
Input (224×224×3) → Xception Backbone (ImageNet)
                          ↓
              Squeeze-Excitation Attention
                          ↓
              Multi-Head Self-Attention (8 heads)
                          ↓
              Residual Classifier Blocks
                          ↓
              Binary Output (Anemic / Non-Anemic)
```

**Novel Components:**
- **Channel Attention (SE Blocks)**: Focus on discriminative color channels
- **Multi-Head Self-Attention**: Capture spatial relationships
- **Residual Connections**: Stable gradient flow

#### 2. Diabetes Detection (Tongue)

**Architecture:** MobileNetV2 + Enhanced Classifier

```
Input (224×224×3) → MobileNetV2 Backbone
                          ↓
              Feature Extraction (1280-dim)
                          ↓
              Residual Block (1280 → 512)
              SE Attention
              Residual Block (512 → 256)
                          ↓
              Binary Output (Diabetic / Non-Diabetic)
```

![](anemia-diabetes.jpeg)
#### 3. Jaundice Detection (Novel Dual-Branch 1DCNN)

**Architecture:** Dual-Branch 1D CNN with Color Calibration

```
                    Input Image
                         │
           ┌─────────────┴─────────────┐
           ▼                           ▼
    Yellow Card Detection      Skin ROI Extraction
           │                           │
           ▼                           │
    Color Balancing (LAB Space)        │
           │                           │
           └─────────────┬─────────────┘
                         ▼
              ┌──────────┴──────────┐
              ▼                     ▼
         RGB Branch            HSV Branch
     Conv1D → BN → ReLU    Conv1D → BN → ReLU
     Conv1D → BN → ReLU    Conv1D → BN → ReLU
     MaxPool → Flatten     MaxPool → Flatten
              │                     │
              └──────────┬──────────┘
                         ▼
                   Concatenation
                         ▼
              Dense → Bilirubin Level (TSB)
```

**Innovation:** First mobile implementation of paper-based jaundice detection with dual color space processing.

![](jaundice.jpeg)

### 🤖 LLM Integration

#### Vision-Language Model (Qwen2.5-VL-72B) Prompts

The VLM analyzes cropped images using disease-specific prompts to identify visual biomarkers. It receives both the image and the ML model's classification results, then provides observations that either support or contradict the prediction.

**Anemia Detection (Eye) Prompt:**
```
Analyze this lower eyelid image for anemia detection. Focus on:
1. Conjunctiva color (pale pink/white indicates anemia, deep red/pink indicates normal)
2. Blood vessel visibility and density
3. Overall tissue color and appearance
4. Any pallor or discoloration
Provide a detailed medical description focusing on anemia-related visual indicators.
```

**Anemia Detection (Palm) Prompt:**
```
Analyze this palm image for anemia detection. Focus on:
1. Palm color (pale/white indicates anemia, pink/red indicates normal)
2. Skin tone and pigmentation
3. Blood circulation indicators
4. Overall appearance and any pallor
Provide a detailed medical description focusing on anemia-related visual indicators in the palm.
```

**Diabetes Detection (Tongue) Prompt:**
```
Analyze this tongue image for diabetes detection. Focus on:
1. Tongue color and coating
2. Surface texture and appearance
3. Any cracks, dryness, or unusual patterns
4. Coating thickness and color (white/yellow coating may indicate diabetes)
5. Overall moisture level
Provide a detailed medical description focusing on diabetes-related visual indicators.
```

**Jaundice Detection (Palm) Prompt:**
```
Analyze this palm image for jaundice detection. Focus on:
1. Yellow discoloration or tinge in the skin
2. Overall palm color (yellow indicates high bilirubin)
3. Skin tone and pigmentation changes
4. Any signs of bile pigmentation in palm creases
5. Comparison to normal pink/healthy palm color
Provide a detailed medical description focusing on jaundice-related visual indicators.
```

#### VLM Response with ML Model Results

The VLM also receives the ML classification results and is asked to:
1. Describe visual observations in the segmented body part
2. Indicate whether observations align with or contradict the model prediction
3. Provide an independent assessment of the screening result

This cross-validation between ML and VLM ensures more reliable predictions.

#### Medical Report Generation (Qwen3-32B)

The reasoning model synthesizes all findings into a comprehensive medical report:
- **Disease Verification**: Cross-validates ML prediction with VLM visual analysis
- **Severity Assessment**: Rates severity (Mild/Moderate/Severe/Critical) based on confidence and visual indicators
- **Medical Reasoning**: Explains which visual features support or contradict the diagnosis
- **Recommendations**: Lifestyle modifications, dietary suggestions, and medication guidance
- **Doctor Consultation**: Clear guidance on when to seek professional medical attention

---

## App Features

### 1. Voice-First Conversational Interface

- **Natural Speech Input**: Talk to the app like a family member
- **Hindi/English Code-Switching**: Mix languages naturally
- **Context-Aware Responses**: Remembers conversation history
- **Intent Detection**: Understands "check my sugar" → diabetes screening

### 2. Intelligent Image Capture

```
Guided Instructions → Camera Capture → Auto-Segmentation → 
Quality Check → Crop → Classification → VLM Analysis → Report
```

### 3. Mental Health Assessments

| Assessment | Questions | Approach |
|------------|-----------|----------|
| Depression | 5 AI-generated | Mood, energy, sleep, interest, outlook |
| Anxiety | 5 AI-generated | Worry, physical symptoms, relaxation |
| Stress | 5 AI-generated | Coping, overwhelm, triggers |
| OCD | 5 AI-generated | Obsessive thoughts, compulsive behaviors |
| ADHD | 5 AI-generated | Focus, hyperactivity, impulsivity |
| PTSD | 5 AI-generated | Trauma, flashbacks, avoidance |

### 4. Elderly-Friendly UX

- Large touch targets (48dp minimum)
- High contrast text
- Step-by-step guidance
- Graceful error recovery
- Progress indicators

---

## Scalability

### Current Architecture Scalability

| Component | Scaling Strategy |
|-----------|------------------|
| Mobile App | Native scaling via app stores |
| Backend Services | Horizontal scaling via Docker replicas |
| ML Models | GPU cluster with load balancing |
| LLM Services | vLLM with continuous batching |

### Designed for Rural India

| Feature | Implementation |
|---------|----------------|
| **Low Bandwidth** | Compressed images (<500KB), efficient API calls |
| **Offline Mode** | ONNX/TFLite models for on-device inference (planned) |
| **Local Languages** | Voice input handles Hindi naturally |
| **Low-End Devices** | Flutter optimized for Android Go |

### Infrastructure Scaling

```
                    ┌─────────────────┐
                    │   Load Balancer │
                    └────────┬────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  API Gateway  │    │  API Gateway  │    │  API Gateway  │
│   Instance 1  │    │   Instance 2  │    │   Instance N  │
└───────┬───────┘    └───────┬───────┘    └───────┬───────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             ▼
                    ┌─────────────────┐
                    │  Service Mesh   │
                    └────────┬────────┘
                             │
    ┌───────────┬────────────┼────────────┬───────────┐
    ▼           ▼            ▼            ▼           ▼
┌───────┐  ┌───────┐   ┌──────────┐  ┌───────┐  ┌───────┐
│Segment│  │Classify│  │   LLM    │  │  VLM  │  │ Cache │
│ Pods  │  │  Pods  │  │  Cluster │  │Cluster│  │ Layer │
└───────┘  └───────┘   └──────────┘  └───────┘  └───────┘
```

### Cost Optimization

| Strategy | Savings |
|----------|---------|
| Model Quantization (INT8) | 75% memory reduction |
| Batch Inference | 3x throughput improvement |
| Edge Deployment | Reduced cloud costs |
| Caching | Repeat query optimization |

---

## Future Enhancements

### Short-Term (3-6 months)

| Enhancement | Description | Impact |
|-------------|-------------|--------|
| **On-Device ML** | TFLite/CoreML models for offline screening | Works without internet |
| **Regional Languages** | Tamil, Telugu, Kannada voice support | Wider accessibility |
| **Report Sharing** | WhatsApp/SMS integration | Easy family sharing |
| **ASHA Worker Integration** | Dashboard for community health workers | Systematic screening |

### Medium-Term (6-12 months)

| Enhancement | Description | Impact |
|-------------|-------------|--------|
| **Additional Diseases** | Thyroid (eye), COPD (nail beds), Heart (lips) | Expanded screening |
| **Video Analysis** | Facial movement for stroke/Parkinson's | Neurological screening |
| **Longitudinal Tracking** | Health history and trend analysis | Disease progression monitoring |
| **Telemedicine Integration** | One-tap doctor consultation booking | Seamless care continuity |

### Long-Term (12-24 months)

| Enhancement | Description | Impact |
|-------------|-------------|--------|
| **Federated Learning** | Privacy-preserving model improvement | Better models without data sharing |
| **Wearable Integration** | Connect with smartwatches, oximeters | Continuous monitoring |
| **Predictive Analytics** | Risk prediction from historical data | Preventive healthcare |
| **Government Integration** | Link with Ayushman Bharat, ABHA | Unified health records |

### Research Directions

1. **Multi-Disease Detection**: Single image analyzing multiple conditions
2. **Severity Estimation**: Not just presence but severity levels
3. **Temporal Analysis**: Disease progression from multiple visits
4. **Cross-Modal Learning**: Combining voice biomarkers with visual analysis

---

## Deployment

### Prerequisites

- Docker & Docker Compose
- NVIDIA Container Toolkit (for GPU)
- 16GB+ RAM for backend services
- Trained model weights

### Quick Start

```bash
# Clone repository
git clone <repo-url>
cd jilo/app

# Create models directory and add weights
mkdir -p models/{tongue-segmentation,palm-segmentation,eye-segmentation}
mkdir -p models/{diabetes-detection,anemia-detection,palm-anemia-detection,jaundice-detection}

# Place model weights:
# - models/tongue-segmentation/best.pt
# - models/diabetes-detection/best_model.pth
# - models/anemia-detection/best_model.pth
# - (similar for other services)

# Build and start
docker compose up -d --build

# Check health
curl http://localhost:8000/health  # Diabetes
curl http://localhost:8001/health  # Anemia
curl http://localhost:8004/health  # Tongue Segmentation
```

### Service Ports

| Service | Port | Description |
|---------|------|-------------|
| Diabetes Detection | 8000 | Tongue-based diabetes classification |
| Anemia Detection (Eye) | 8001 | Eye conjunctiva anemia detection |
| Eye Segmentation | 8002 | YOLOv8 lower eye segmentation |
| Palm Anemia Detection | 8003 | Palm-based anemia detection |
| Tongue Segmentation | 8004 | YOLOv8 tongue segmentation |
| Palm Segmentation | 8005 | YOLOv8 palm segmentation |
| Jaundice Detection | 8006 | Bilirubin level estimation |

### Running Without GPU

Comment out the `deploy` section in `docker-compose.yml`:

```yaml
# deploy:
#   resources:
#     reservations:
#       devices:
#         - driver: nvidia
#           count: all
#           capabilities: [gpu]
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `/app/weights/best.pt` | Path to model weights |
| `CONF_THRESHOLD` | `0.25` | Segmentation confidence threshold |
| `IOU_THRESHOLD` | `0.7` | NMS IoU threshold |

---

## Project Structure

```
jilo/app/
├── lib/                          # Flutter app source
│   ├── config/                   # Backend configuration
│   │   └── backend_config.dart   # API endpoints, timeouts, prompts
│   ├── models/                   # Data models
│   │   ├── disease_type.dart     # Disease enums and extensions
│   │   ├── chat_message.dart     # Chat message model
│   │   └── mental_health_assessment.dart
│   ├── screens/                  # UI screens
│   │   └── chat_screen.dart      # Main chat interface
│   ├── services/                 # Business logic
│   │   ├── ai_service.dart       # LLM/VLM integration
│   │   ├── health_service.dart   # Disease detection APIs
│   │   ├── chat_bot_service.dart # Chat orchestration
│   │   └── mental_health_service.dart
│   ├── theme/                    # App theming
│   │   └── app_theme.dart        # Colors, typography
│   └── widgets/                  # Reusable components
│       ├── chat_input.dart       # Voice/text input widget
│       ├── message_bubble.dart   # Chat bubble widget
│       └── typing_indicator.dart
├── backend/                      # Python ML services
│   ├── Anemia_Detection/         # Eye-based anemia model
│   ├── Palm-Anemia_Detection/    # Palm-based anemia model
│   ├── Tounge-Detection/         # Diabetes detection
│   ├── Tounge-Segmentation/      # YOLOv8 tongue segmentation
│   └── Jaundice-Bilirubin-Prediction/
├── android/                      # Android native code
├── ios/                          # iOS native code
├── docker-compose.yml            # Docker orchestration
└── pubspec.yaml                  # Flutter dependencies
```

---

## Evaluation Criteria Alignment

| Criteria | Implementation | Score Focus |
|----------|---------------|-------------|
| **Signal Capture (20)** | Guided camera capture, YOLOv8 auto-crop, elderly-friendly UX | Smooth workflow |
| **AI Processing (20)** | Segmentation → Classification → VLM → LLM pipeline | Multi-signal fusion |
| **Prediction Quality (20)** | Attention mechanisms, three-stage validation | Medical alignment |
| **Technical Execution (20)** | Clean Flutter architecture, FastAPI microservices | End-to-end loop |
| **Innovation (20)** | Voice-first design, mental health, dual 1DCNN, companion model | Novelty |

---

## Technical Innovations Summary

| Innovation | Description |
|------------|-------------|
| **Dual-Branch 1DCNN** | Novel architecture using RGB + HSV with yellow card calibration |
| **Attention-Enhanced Transfer Learning** | SE + Multi-Head Attention in classifier heads |
| **Three-Stage Validation** | ML → VLM → LLM for reliable predictions |
| **Voice-First Companion** | Elderly-friendly conversational interface |
| **Mental Health via LLM** | AI-driven assessment with natural language |
| **Auto-Crop via Segmentation** | YOLOv8 polygon masks for precise extraction |
| **Color Calibration** | LAB color space adjustment for consistent analysis |
| **Post-Training Quantization** | FP16/INT8/ONNX for edge deployment |

---

## Team

**IIT BHU - Inter IIT Tech Meet 14**

---

## License

This project was developed for Inter IIT Tech Meet 14 by Jilo Health.

---

<p align="center">
  <b>Bringing healthcare to India's missing middle, one voice conversation at a time.</b>
  <br><br>
  <i>"Voice is the most natural interface for the elderly. JiloAI becomes their trusted health companion."</i>
</p>
