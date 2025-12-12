"""
Enhanced Model Architecture for Diabetes Detection (Transfer Learning)
Features: Attention mechanisms, residual connections, multi-scale processing
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from typing import Optional, Tuple, List, Dict
import config
import math

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    warnings.warn("timm not installed. Only legacy CNN will be available.")


# ============================================================================
# Attention Modules
# ============================================================================

class ChannelAttention(nn.Module):
    """Channel Attention Module (CAM) - focuses on 'what' is meaningful"""
    
    def __init__(self, in_channels: int, reduction: int = 16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: (batch, channels)
        avg_out = self.fc(x)
        max_out = self.fc(x)
        out = avg_out + max_out
        return self.sigmoid(out) * x


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for feature recalibration"""
    
    def __init__(self, channels: int, reduction: int = 16):
        super(SqueezeExcitation, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction, bias=False)
        self.fc2 = nn.Linear(channels // reduction, channels, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: (batch, channels)
        w = self.fc1(x)
        w = self.relu(w)
        w = self.fc2(w)
        w = self.sigmoid(w)
        return x * w


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention for feature enhancement"""
    
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super(MultiHeadAttention, self).__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x: (batch, dim)
        batch_size = x.size(0)
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(batch_size, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Combine heads
        out = (attn @ v).reshape(batch_size, self.dim)
        out = self.proj(out)
        
        return out


# ============================================================================
# Enhanced Classifier Components
# ============================================================================

class ResidualBlock(nn.Module):
    """Residual block for classifier with optional attention"""
    
    def __init__(self, in_features: int, out_features: int, 
                 dropout: float = 0.5, use_attention: bool = True):
        super(ResidualBlock, self).__init__()
        
        self.fc1 = nn.Linear(in_features, out_features)
        self.bn1 = nn.BatchNorm1d(out_features)
        self.fc2 = nn.Linear(out_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        
        # Attention
        self.use_attention = use_attention
        if use_attention:
            self.attention = SqueezeExcitation(out_features)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if in_features != out_features:
            self.shortcut = nn.Sequential(
                nn.Linear(in_features, out_features),
                nn.BatchNorm1d(out_features)
            )
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        
        if self.use_attention:
            out = self.attention(out)
        
        out += identity
        out = self.relu(out)
        
        return out


class EnhancedClassifierHead(nn.Module):
    """Enhanced classifier with attention and residual connections"""
    
    def __init__(self, in_features: int, num_classes: int, 
                 dropout: float = 0.5, use_attention: bool = True,
                 use_residual: bool = True):
        super(EnhancedClassifierHead, self).__init__()
        
        # Adaptive hidden sizes
        hidden1 = min(512, in_features // 2)
        hidden2 = min(256, hidden1 // 2)
        
        self.use_residual = use_residual
        
        if use_residual:
            # Residual pathway
            self.block1 = ResidualBlock(in_features, hidden1, dropout, use_attention)
            self.block2 = ResidualBlock(hidden1, hidden2, dropout / 2, use_attention)
        else:
            # Standard pathway
            self.block1 = nn.Sequential(
                nn.Linear(in_features, hidden1),
                nn.BatchNorm1d(hidden1),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )
            self.block2 = nn.Sequential(
                nn.Linear(hidden1, hidden2),
                nn.BatchNorm1d(hidden2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout / 2)
            )
        
        # Optional multi-head attention
        self.use_attention = use_attention
        if use_attention and not use_residual:
            self.mha = MultiHeadAttention(hidden2, num_heads=8, dropout=dropout/2)
        
        # Final classifier
        self.classifier = nn.Linear(hidden2, num_classes)
        
        # Store dimensions for embedding extraction
        self.hidden2_dim = hidden2
    
    def forward(self, x, return_embedding=False):
        x = self.block1(x)
        x = self.block2(x)
        
        # Apply attention if configured
        if self.use_attention and not self.use_residual:
            x = x + self.mha(x)  # Residual connection with attention
        
        if return_embedding:
            return x
        
        out = self.classifier(x)
        return out


class DiabetesXception(nn.Module):
    """
    Transfer Learning Model for Diabetes Detection
    Based on Xception/MobileNet architectures with enhanced classifier
    """
    
    # Supported architectures and their properties
    SUPPORTED_ARCHITECTURES = {
        'mobilenet': {'blocks': 13, 'features': 1024, 'block_prefix': 'blocks'},
        'mobilenetv2_100': {'blocks': 7, 'features': 1280, 'block_prefix': 'blocks'},
        'mobilenetv3_large_100': {'blocks': 6, 'features': 960, 'block_prefix': 'blocks'},
        'mobilenetv3_small_100': {'blocks': 5, 'features': 576, 'block_prefix': 'blocks'},
        'xception': {'blocks': 12, 'features': 2048, 'block_prefix': 'block'},
        'xception41': {'blocks': 12, 'features': 2048, 'block_prefix': 'block'},
        'xception65': {'blocks': 16, 'features': 2048, 'block_prefix': 'block'},
        'xception71': {'blocks': 18, 'features': 2048, 'block_prefix': 'block'},
    }
    
    def __init__(self, 
                 num_classes: int = 2, 
                 dropout: float = 0.5,
                 freeze_layers: bool = True, 
                 num_layers_to_finetune: int = 2,
                 architecture: str = 'mobilenetv2_100',
                 pretrained: bool = True,
                 use_attention: bool = True,
                 use_residual: bool = True,
                 use_enhanced_classifier: bool = True):
        """
        Initialize the enhanced model with attention and residual connections
        
        Args:
            num_classes: Number of output classes (must be >= 2)
            dropout: Dropout probability (must be in [0, 1))
            freeze_layers: Whether to freeze the backbone layers
            num_layers_to_finetune: Number of final blocks to unfreeze (>= 0)
            architecture: Architecture name (xception, mobilenetv2_100, etc.)
            pretrained: Use pretrained weights
            use_attention: Use attention mechanisms in classifier
            use_residual: Use residual connections in classifier
            use_enhanced_classifier: Use enhanced classifier head (vs simple)
        """
        super(DiabetesXception, self).__init__()
        
        # Validate inputs
        self._validate_inputs(num_classes, dropout, num_layers_to_finetune, architecture)
        
        self.num_classes = num_classes
        self.dropout_prob = dropout
        self.architecture = architecture
        self.use_attention = use_attention
        self.use_residual = use_residual
        self.use_enhanced_classifier = use_enhanced_classifier
        
        # Load pretrained model
        try:
            self.backbone = self._load_backbone(architecture, pretrained)
            num_features = self.backbone.num_features
        except Exception as e:
            raise RuntimeError(f"Failed to load {architecture} backbone: {str(e)}")
        
        # Remove the original classifier
        try:
            self.backbone.reset_classifier(0)
        except Exception as e:
            raise RuntimeError(f"Failed to reset classifier: {str(e)}")
        
        # Freeze layers
        if freeze_layers:
            self._freeze_and_unfreeze_layers(num_layers_to_finetune)
        
        # Build classifier
        try:
            if use_enhanced_classifier:
                self.classifier = EnhancedClassifierHead(
                    num_features, num_classes, dropout, 
                    use_attention, use_residual
                )
                classifier_type = "Enhanced (Attention + Residual)" if use_attention and use_residual else \
                                 "Enhanced (Residual)" if use_residual else \
                                 "Enhanced (Attention)" if use_attention else "Enhanced"
            else:
                self.classifier = self._build_simple_classifier(num_features, num_classes, dropout)
                classifier_type = "Simple"
            
            if not use_enhanced_classifier:
                self._initialize_classifier()
        except Exception as e:
            raise RuntimeError(f"Failed to build classifier: {str(e)}")
        
        print(f"✓ {architecture} model created successfully")
        print(f"  - Backbone features: {num_features}")
        print(f"  - Output classes: {num_classes}")
        print(f"  - Dropout: {dropout}")
        print(f"  - Classifier: {classifier_type}")
    
    def _validate_inputs(self, num_classes: int, dropout: float, 
                        num_layers: int, architecture: str):
        """Validate all input parameters"""
        if not TIMM_AVAILABLE:
            raise RuntimeError("timm library is required but not installed. Run: pip install timm")
        
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        
        if num_layers < 0:
            raise ValueError(f"num_layers_to_finetune must be >= 0, got {num_layers}")
        
        if architecture not in self.SUPPORTED_ARCHITECTURES:
            supported = ', '.join(self.SUPPORTED_ARCHITECTURES.keys())
            raise ValueError(f"architecture must be one of [{supported}], got '{architecture}'")
    
    def _load_backbone(self, architecture: str, pretrained: bool):
        """Load backbone model"""
        print(f"Loading {architecture} model (pretrained={pretrained})...")
        
        try:
            backbone = timm.create_model(architecture, pretrained=pretrained)
        except Exception as e:
            # Fallback to mobilenetv2_100 if specific architecture fails
            if architecture != 'mobilenetv2_100':
                warnings.warn(f"Failed to load {architecture}, falling back to mobilenetv2_100")
                backbone = timm.create_model('mobilenetv2_100', pretrained=pretrained)
            else:
                raise
        
        return backbone
    
    def _freeze_and_unfreeze_layers(self, num_layers_to_finetune: int):
        """Freeze backbone and unfreeze specified layers"""
        print("Freezing backbone layers...")
        
        # Freeze all parameters
        frozen_count = 0
        for param in self.backbone.parameters():
            param.requires_grad = False
            frozen_count += 1
        
        print(f"  ✓ Froze {frozen_count} parameter tensors")
        
        if num_layers_to_finetune <= 0:
            print("  No layers unfrozen (training classifier only)")
            return
        
        # Get architecture info
        arch_info = self.SUPPORTED_ARCHITECTURES.get(self.architecture, {'blocks': 12, 'block_prefix': 'block'})
        total_blocks = arch_info['blocks']
        block_prefix = arch_info.get('block_prefix', 'block')
        
        # Validate num_layers_to_finetune
        if num_layers_to_finetune > total_blocks:
            warnings.warn(
                f"num_layers_to_finetune ({num_layers_to_finetune}) > total blocks "
                f"({total_blocks}). Using {total_blocks} instead."
            )
            num_layers_to_finetune = total_blocks
        
        # Unfreeze last N blocks
        print(f"Unfreezing last {num_layers_to_finetune} blocks for fine-tuning...")
        blocks_to_unfreeze = list(range(
            total_blocks - num_layers_to_finetune + 1, 
            total_blocks + 1
        ))
        
        unfrozen_blocks = 0
        unfrozen_params = 0
        
        # Try different block naming patterns
        for block_idx in blocks_to_unfreeze:
            block_found = False
            
            for name_pattern in [f'{block_prefix}.{block_idx}', f'{block_prefix}{block_idx}', 
                                 f'block{block_idx}', f'blocks.{block_idx}']:
                for name, module in self.backbone.named_modules():
                    if name == name_pattern or name.startswith(name_pattern + '.'):
                        for param in module.parameters():
                            param.requires_grad = True
                            unfrozen_params += 1
                        if not block_found:
                            print(f"  ✓ Unfroze {name_pattern}")
                            unfrozen_blocks += 1
                            block_found = True
                        break
                if block_found:
                    break
        
        # Alternative unfreezing strategy if needed
        if unfrozen_blocks == 0:
            print(f"  Using alternative unfreezing strategy (last {num_layers_to_finetune*10}% of layers)...")
            all_params = list(self.backbone.named_parameters())
            num_to_unfreeze = max(1, len(all_params) * num_layers_to_finetune // 10)
            
            for name, param in all_params[-num_to_unfreeze:]:
                param.requires_grad = True
                unfrozen_params += 1
            
            print(f"  ✓ Unfroze {unfrozen_params} parameter tensors")
    
    def _build_simple_classifier(self, num_features: int, num_classes: int, dropout: float):
        """Build simple classifier head"""
        hidden1 = min(512, num_features // 2)
        hidden2 = min(256, hidden1 // 2)
        
        classifier = nn.Sequential(
            nn.Linear(num_features, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden2, num_classes)
        )
        
        return classifier
    
    def _initialize_classifier(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input, got shape {x.shape}")
        
        if x.size(1) != 3:
            raise ValueError(f"Expected 3 channels, got {x.size(1)}")
        
        # Extract features from backbone
        features = self.backbone(x)
        
        # Pass through classifier
        if self.use_enhanced_classifier:
            output = self.classifier(features, return_embedding=False)
        else:
            output = self.classifier(features)
        
        return output
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get feature embeddings"""
        features = self.backbone(x)
        
        if self.use_enhanced_classifier:
            embeddings = self.classifier(features, return_embedding=True)
        else:
            # Extract from simple classifier
            x = self.classifier[0](features)
            x = self.classifier[1](x)
            x = self.classifier[2](x)
            x = self.classifier[3](x)
            x = self.classifier[4](x)
            x = self.classifier[5](x)
            embeddings = self.classifier[6](x)
        
        return embeddings


def create_model(num_classes: Optional[int] = None, 
                dropout: Optional[float] = None, 
                device: str = 'cpu',
                use_xception: bool = True, 
                freeze_layers: bool = True, 
                num_layers_to_finetune: int = 2,
                architecture: str = 'mobilenetv2_100',
                pretrained: bool = True,
                use_attention: bool = True,
                use_residual: bool = True,
                use_enhanced_classifier: bool = True) -> nn.Module:
    """
    Factory function to create and initialize the model
    
    Args:
        num_classes: Number of output classes (default: from config)
        dropout: Dropout probability (default: from config)
        device: Device to load model on
        use_xception: Whether to use transfer learning
        freeze_layers: Whether to freeze backbone layers
        num_layers_to_finetune: Number of final blocks to unfreeze
        architecture: Architecture name
        pretrained: Use pretrained weights
        use_attention: Use attention mechanisms
        use_residual: Use residual connections
        use_enhanced_classifier: Use enhanced classifier head
        
    Returns:
        model: Initialized model
    """
    # Get defaults from config
    if num_classes is None:
        num_classes = getattr(config, 'NUM_CLASSES', 2)
    
    if dropout is None:
        dropout = getattr(config, 'CNN_CONFIG', {}).get('dropout', 0.5)
    
    # Validate device
    if isinstance(device, str):
        device = torch.device(device)
    
    try:
        if use_xception:
            model = DiabetesXception(
                num_classes=num_classes, 
                dropout=dropout,
                freeze_layers=freeze_layers,
                num_layers_to_finetune=num_layers_to_finetune,
                architecture=architecture,
                pretrained=pretrained,
                use_attention=use_attention,
                use_residual=use_residual,
                use_enhanced_classifier=use_enhanced_classifier
            )
        else:
            raise ValueError("Legacy CNN not implemented for diabetes detection")
        
        # Move to device
        try:
            model = model.to(device)
            print(f"✓ Model moved to {device}")
        except Exception as e:
            warnings.warn(f"Failed to move model to {device}: {str(e)}. Using CPU.")
            model = model.to('cpu')
        
        return model
        
    except Exception as e:
        raise RuntimeError(f"Failed to create model: {str(e)}")


def count_parameters(model: nn.Module, only_trainable: bool = True) -> int:
    """Count model parameters"""
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    print("Testing Diabetes Detection Model\n")
    
    try:
        # Test model creation
        print("1. Creating model...")
        model = create_model(use_xception=True, device='cpu')
        
        # Test forward pass
        print("\n2. Testing forward pass...")
        batch_size = 4
        dummy_input = torch.randn(batch_size, 3, 224, 224)
        output = model(dummy_input)
        print(f"   ✓ Input shape: {dummy_input.shape}")
        print(f"   ✓ Output shape: {output.shape}")
        
        # Test embedding extraction
        print("\n3. Testing embedding extraction...")
        embeddings = model.get_embedding(dummy_input)
        print(f"   ✓ Embedding shape: {embeddings.shape}")
        
        print("\n✓ ALL TESTS PASSED")
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()

