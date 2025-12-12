import 'dart:convert';
import 'dart:io';
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';
import '../config/backend_config.dart';
import '../models/disease_type.dart';

/// Result of a segmentation API call
class SegmentationResult {
  final bool success;
  final double confidence;
  final String? error;
  final Map<String, dynamic>? data;
  final List<int>? boundingBox; // [x1, y1, x2, y2]

  SegmentationResult({
    required this.success,
    this.confidence = 0.0,
    this.error,
    this.data,
    this.boundingBox,
  });

  factory SegmentationResult.failure(String error) {
    return SegmentationResult(success: false, error: error);
  }

  bool get hasBoundingBox => boundingBox != null && boundingBox!.length == 4;
}

/// Result of a classification API call
class ClassificationResult {
  final bool success;
  final String? className;
  final double confidence;
  final Map<String, dynamic>? probabilities;
  final String? error;
  final String? filename;
  final String? imageSize;

  ClassificationResult({
    required this.success,
    this.className,
    this.confidence = 0.0,
    this.probabilities,
    this.error,
    this.filename,
    this.imageSize,
  });

  factory ClassificationResult.failure(String error) {
    return ClassificationResult(success: false, error: error);
  }

  /// Check if the result indicates a healthy/normal condition
  bool get isHealthy {
    if (className == null) return false;
    final lower = className!.toLowerCase();
    return lower.contains('healthy') ||
        lower.contains('normal') ||
        lower.contains('non');
  }
}

/// Complete analysis result combining all steps
class HealthAnalysisResult {
  final bool success;
  final SegmentationResult? segmentation;
  final ClassificationResult? classification;
  final String? visualAnalysis;
  final String? medicalReport;
  final String? croppedImagePath;
  final String? error;

  HealthAnalysisResult({
    required this.success,
    this.segmentation,
    this.classification,
    this.visualAnalysis,
    this.medicalReport,
    this.croppedImagePath,
    this.error,
  });

  factory HealthAnalysisResult.failure(String error) {
    return HealthAnalysisResult(success: false, error: error);
  }
}

/// Service for interacting with health detection backend
class HealthService {
  /// Get the segmentation endpoint for a disease type
  static String _getSegmentationEndpoint(
    DiseaseType diseaseType, {
    AnemiaImageSource? anemiaSource,
  }) {
    switch (diseaseType) {
      case DiseaseType.diabetes:
        return BackendConfig.endpoints['tongue_segmentation']!;
      case DiseaseType.jaundice:
        return BackendConfig.endpoints['palm_segmentation']!;
      case DiseaseType.anemia:
        if (anemiaSource == AnemiaImageSource.palm) {
          return BackendConfig.endpoints['palm_segmentation']!;
        }
        return BackendConfig.endpoints['lower_eye_segmentation']!;
    }
  }

  /// Get the classification endpoint for a disease type
  static String _getClassificationEndpoint(
    DiseaseType diseaseType, {
    AnemiaImageSource? anemiaSource,
  }) {
    switch (diseaseType) {
      case DiseaseType.diabetes:
        return BackendConfig.endpoints['diabetes_detection']!;
      case DiseaseType.anemia:
        if (anemiaSource == AnemiaImageSource.palm) {
          return BackendConfig.endpoints['palm_disease_detection']!;
        }
        return BackendConfig.endpoints['anemia_detection']!;
      case DiseaseType.jaundice:
        return BackendConfig.endpoints['jaundice_detection']!;
    }
  }

  /// Get MIME type from file extension
  static String _getMimeType(String filePath) {
    final extension = filePath.split('.').last.toLowerCase();
    switch (extension) {
      case 'jpg':
      case 'jpeg':
        return 'image/jpeg';
      case 'png':
        return 'image/png';
      case 'gif':
        return 'image/gif';
      case 'webp':
        return 'image/webp';
      case 'bmp':
        return 'image/bmp';
      default:
        return 'image/jpeg';
    }
  }

  /// Crop image using bounding box coordinates
  static Future<String?> cropImageFromBbox(
    String imagePath,
    List<int> bbox,
  ) async {
    try {
      // Load the original image
      final file = File(imagePath);
      final bytes = await file.readAsBytes();
      final image = img.decodeImage(bytes);

      if (image == null) {
        return null;
      }

      // Extract bbox coordinates
      int x1 = bbox[0].clamp(0, image.width - 1);
      int y1 = bbox[1].clamp(0, image.height - 1);
      int x2 = bbox[2].clamp(0, image.width);
      int y2 = bbox[3].clamp(0, image.height);

      // Ensure valid dimensions
      if (x2 <= x1 || y2 <= y1) {
        return null;
      }

      // Crop the image
      final cropped = img.copyCrop(
        image,
        x: x1,
        y: y1,
        width: x2 - x1,
        height: y2 - y1,
      );

      // Save to temporary file
      final tempDir = await getTemporaryDirectory();
      final tempPath =
          '${tempDir.path}/cropped_${DateTime.now().millisecondsSinceEpoch}.jpg';
      final croppedFile = File(tempPath);
      await croppedFile.writeAsBytes(img.encodeJpg(cropped, quality: 95));

      return tempPath;
    } catch (e) {
      return null;
    }
  }

  /// Send multipart request using HttpClient for better connection handling
  static Future<Map<String, dynamic>> _sendMultipartRequest(
    String url,
    String imagePath, {
    Duration? timeout,
  }) async {
    final client = HttpClient();
    // Increase timeouts for large responses
    client.connectionTimeout = BackendConfig.requestTimeout;
    client.idleTimeout = const Duration(seconds: 120);

    try {
      final uri = Uri.parse(url);
      final request = await client.postUrl(uri);

      // Read file
      final file = File(imagePath);
      final bytes = await file.readAsBytes();
      final filename = imagePath.split('/').last;
      final mimeType = _getMimeType(imagePath);

      // Create multipart boundary
      final boundary =
          '----DartFormBoundary${DateTime.now().millisecondsSinceEpoch}';

      request.headers.set(
        HttpHeaders.contentTypeHeader,
        'multipart/form-data; boundary=$boundary',
      );

      // Build multipart body
      final bodyBytes = <int>[];

      // Add file part
      bodyBytes.addAll(utf8.encode('--$boundary\r\n'));
      bodyBytes.addAll(
        utf8.encode(
          'Content-Disposition: form-data; name="file"; filename="$filename"\r\n',
        ),
      );
      bodyBytes.addAll(utf8.encode('Content-Type: $mimeType\r\n\r\n'));
      bodyBytes.addAll(bytes);
      bodyBytes.addAll(utf8.encode('\r\n'));

      // End boundary
      bodyBytes.addAll(utf8.encode('--$boundary--\r\n'));

      request.headers.set(
        HttpHeaders.contentLengthHeader,
        bodyBytes.length.toString(),
      );
      request.add(bodyBytes);

      // Get response with specified timeout
      final response = await request.close().timeout(
        timeout ?? BackendConfig.responseTimeout,
      );

      // Read response body in chunks to handle large responses
      final responseBytes = <int>[];
      await for (final chunk in response) {
        responseBytes.addAll(chunk);
      }

      final responseBody = utf8.decode(responseBytes);

      if (response.statusCode == 200) {
        return {
          'success': true,
          'statusCode': response.statusCode,
          'body': jsonDecode(responseBody),
        };
      } else {
        String errorMsg = 'Server error: ${response.statusCode}';
        try {
          final errorData = jsonDecode(responseBody);
          if (errorData['detail'] != null) {
            errorMsg = errorData['detail'].toString();
          }
        } catch (_) {}
        return {
          'success': false,
          'statusCode': response.statusCode,
          'error': errorMsg,
        };
      }
    } on SocketException catch (e) {
      return {'success': false, 'error': 'Network error: ${e.message}'};
    } on HttpException catch (e) {
      return {'success': false, 'error': 'HTTP error: ${e.message}'};
    } catch (e) {
      return {'success': false, 'error': 'Connection error: ${e.toString()}'};
    } finally {
      client.close();
    }
  }

  /// Check server health
  static Future<bool> checkServerHealth(String url, String serviceName) async {
    try {
      final client = HttpClient();
      client.connectionTimeout = const Duration(seconds: 5);

      final uri = Uri.parse('$url/health');
      final request = await client.getUrl(uri);
      final response = await request.close().timeout(
        const Duration(seconds: 5),
      );

      client.close();
      return response.statusCode == 200;
    } catch (e) {
      return false;
    }
  }

  /// Send image to segmentation service
  static Future<SegmentationResult> sendToSegmentation(
    String imagePath,
    DiseaseType diseaseType, {
    AnemiaImageSource? anemiaSource,
  }) async {
    try {
      final endpoint = _getSegmentationEndpoint(
        diseaseType,
        anemiaSource: anemiaSource,
      );
      final url = '$endpoint/predict';

      // Add delay to avoid overwhelming servers
      await Future.delayed(BackendConfig.requestDelay);

      final result = await _sendMultipartRequest(url, imagePath);

      if (result['success'] != true) {
        return SegmentationResult.failure(
          result['error'] ?? 'Unknown error occurred',
        );
      }

      final data = result['body'] as Map<String, dynamic>;

      if (data['num_detections'] != null && data['num_detections'] > 0) {
        final masks = data['masks'] as List?;
        if (masks != null && masks.isNotEmpty) {
          // Get best mask by confidence
          double maxConfidence = 0.0;
          Map<String, dynamic>? bestMask;

          for (var mask in masks) {
            final conf = (mask['confidence'] ?? 0.0) as num;
            if (conf > maxConfidence) {
              maxConfidence = conf.toDouble();
              bestMask = mask as Map<String, dynamic>;
            }
          }

          // Extract bounding box from best mask
          List<int>? boundingBox;
          if (bestMask != null && bestMask['bbox'] != null) {
            final bbox = bestMask['bbox'] as List;
            if (bbox.length == 4) {
              boundingBox = bbox.map((e) => (e as num).toInt()).toList();
            }
          }

          return SegmentationResult(
            success: true,
            confidence: maxConfidence * 100,
            data: data,
            boundingBox: boundingBox,
          );
        }
      }

      final bodyPart = anemiaSource != null
          ? anemiaSource.bodyPart
          : diseaseType.bodyPart;
      return SegmentationResult.failure('No $bodyPart detected in the image.');
    } catch (e) {
      return SegmentationResult.failure('Error: ${e.toString()}');
    }
  }

  /// Send image to classification service
  static Future<ClassificationResult> sendToClassification(
    String imagePath,
    DiseaseType diseaseType, {
    AnemiaImageSource? anemiaSource,
  }) async {
    try {
      final endpoint = _getClassificationEndpoint(
        diseaseType,
        anemiaSource: anemiaSource,
      );
      final url = '$endpoint/predict';

      // Add delay to avoid overwhelming servers
      await Future.delayed(BackendConfig.requestDelay);

      final result = await _sendMultipartRequest(url, imagePath);

      if (result['success'] != true) {
        return ClassificationResult.failure(
          result['error'] ?? 'Unknown error occurred',
        );
      }

      final data = result['body'] as Map<String, dynamic>;

      return ClassificationResult(
        success: true,
        className: data['class_name'],
        confidence: ((data['confidence'] ?? 0.0) as num).toDouble(),
        probabilities: data['probabilities'] as Map<String, dynamic>?,
        filename: data['filename'],
        imageSize: data['image_size']?.toString(),
      );
    } catch (e) {
      return ClassificationResult.failure('Error: ${e.toString()}');
    }
  }

  /// Clean up temporary cropped image
  static Future<void> cleanupCroppedImage(String? path) async {
    if (path == null) return;
    try {
      final file = File(path);
      if (await file.exists()) {
        await file.delete();
      }
    } catch (_) {}
  }

  /// Perform complete health analysis workflow
  /// 1. Segmentation -> 2. Crop -> 3. Classification
  static Future<
    ({
      SegmentationResult? segmentation,
      ClassificationResult? classification,
      String? croppedPath,
      String? error,
    })
  >
  performAnalysis(
    String imagePath,
    DiseaseType diseaseType, {
    AnemiaImageSource? anemiaSource,
    bool skipSegmentation = false,
  }) async {
    String? croppedPath;

    try {
      // Step 1: Segmentation
      if (!skipSegmentation) {
        final segResult = await sendToSegmentation(
          imagePath,
          diseaseType,
          anemiaSource: anemiaSource,
        );

        if (!segResult.success) {
          return (
            segmentation: segResult,
            classification: null,
            croppedPath: null,
            error: segResult.error,
          );
        }

        // Check confidence threshold
        if (segResult.confidence < BackendConfig.confidenceThreshold) {
          return (
            segmentation: segResult,
            classification: null,
            croppedPath: null,
            error:
                'Confidence ${segResult.confidence.toStringAsFixed(1)}% is below threshold ${BackendConfig.confidenceThreshold}%. Please try with a clearer image.',
          );
        }

        // Step 2: Crop image using bounding box
        String imageForClassification = imagePath;
        if (segResult.hasBoundingBox) {
          final cropped = await cropImageFromBbox(
            imagePath,
            segResult.boundingBox!,
          );
          if (cropped != null) {
            croppedPath = cropped;
            imageForClassification = cropped;
          }
        }

        // Step 3: Classification
        final classResult = await sendToClassification(
          imageForClassification,
          diseaseType,
          anemiaSource: anemiaSource,
        );

        return (
          segmentation: segResult,
          classification: classResult,
          croppedPath: croppedPath,
          error: classResult.success ? null : classResult.error,
        );
      } else {
        // Skip segmentation, go directly to classification
        final classResult = await sendToClassification(
          imagePath,
          diseaseType,
          anemiaSource: anemiaSource,
        );

        return (
          segmentation: null,
          classification: classResult,
          croppedPath: null,
          error: classResult.success ? null : classResult.error,
        );
      }
    } catch (e) {
      // Clean up on error
      if (croppedPath != null) {
        await cleanupCroppedImage(croppedPath);
      }
      return (
        segmentation: null,
        classification: null,
        croppedPath: null,
        error: 'Analysis error: ${e.toString()}',
      );
    }
  }
}
