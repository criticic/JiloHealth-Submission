/// Types of diseases that can be detected
enum DiseaseType { diabetes, anemia, jaundice }

/// Image source type for anemia detection
enum AnemiaImageSource { eye, palm }

/// Extension methods for DiseaseType
extension DiseaseTypeExtension on DiseaseType {
  /// Get the body part required for detection (default)
  String get bodyPart {
    switch (this) {
      case DiseaseType.diabetes:
        return 'tongue';
      case DiseaseType.jaundice:
        return 'palm';
      case DiseaseType.anemia:
        return 'lower eyelid';
    }
  }

  /// Get body part for anemia based on image source
  String bodyPartForAnemia(AnemiaImageSource source) {
    switch (source) {
      case AnemiaImageSource.eye:
        return 'lower eyelid';
      case AnemiaImageSource.palm:
        return 'palm';
    }
  }

  /// Get the display name of the disease
  String get displayName {
    switch (this) {
      case DiseaseType.diabetes:
        return 'Diabetes';
      case DiseaseType.anemia:
        return 'Anemia';
      case DiseaseType.jaundice:
        return 'Jaundice';
    }
  }

  /// Get positioning tip for capturing image
  String get positioningTip {
    switch (this) {
      case DiseaseType.diabetes:
        return 'Stick tongue out fully';
      case DiseaseType.jaundice:
        return 'Keep palm flat and open';
      case DiseaseType.anemia:
        return 'Pull down lower eyelid gently';
    }
  }

  /// Get positioning tip for anemia based on source
  String positioningTipForAnemia(AnemiaImageSource source) {
    switch (source) {
      case AnemiaImageSource.eye:
        return 'Pull down lower eyelid gently';
      case AnemiaImageSource.palm:
        return 'Keep palm flat and open';
    }
  }

  /// Get the emoji for the disease
  String get emoji {
    switch (this) {
      case DiseaseType.diabetes:
        return '🩺';
      case DiseaseType.anemia:
        return '🩸';
      case DiseaseType.jaundice:
        return '🟡';
    }
  }

  /// Check if this disease supports multiple image sources
  bool get supportsMultipleSources => this == DiseaseType.anemia;

  /// Get description for image requirements
  String get imageRequirementDescription {
    switch (this) {
      case DiseaseType.diabetes:
        return 'Please take a clear photo of your tongue';
      case DiseaseType.anemia:
        return 'Please take a photo of your lower eyelid OR palm';
      case DiseaseType.jaundice:
        return 'Please take a clear photo of your palm';
    }
  }

  /// Get tips for better image quality
  List<String> get imageTips {
    switch (this) {
      case DiseaseType.diabetes:
        return [
          'Ensure good lighting',
          'Stick your tongue out fully',
          'Keep the camera steady',
          'Avoid shadows on the tongue',
        ];
      case DiseaseType.jaundice:
        return [
          'Ensure good lighting',
          'Keep palm flat and open',
          'Keep the camera steady',
          'Avoid shadows on the palm',
        ];
      case DiseaseType.anemia:
        return [
          'Ensure good lighting',
          'For eye: Pull down lower eyelid gently',
          'For palm: Keep palm flat and open',
          'Keep the camera steady',
          'Avoid shadows',
        ];
    }
  }
}

/// Extension methods for AnemiaImageSource
extension AnemiaImageSourceExtension on AnemiaImageSource {
  String get displayName {
    switch (this) {
      case AnemiaImageSource.eye:
        return 'Eye (Lower Eyelid)';
      case AnemiaImageSource.palm:
        return 'Palm';
    }
  }

  String get bodyPart {
    switch (this) {
      case AnemiaImageSource.eye:
        return 'lower eyelid';
      case AnemiaImageSource.palm:
        return 'palm';
    }
  }
}
