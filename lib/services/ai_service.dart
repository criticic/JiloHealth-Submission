import 'dart:convert';
import 'dart:io';
import '../config/backend_config.dart';
import '../models/disease_type.dart';
import 'health_service.dart';

/// Service for interacting with LLM models
class AIService {
  /// Regex pattern to remove thinking tokens from LLM responses
  static final RegExp _thinkingPattern = RegExp(
    r'<think>[\s\S]*?</think>',
    multiLine: true,
    caseSensitive: false,
  );

  /// Remove thinking tokens from LLM response
  static String _cleanThinkingTokens(String response) {
    return response.replaceAll(_thinkingPattern, '').trim();
  }

  /// System prompt for the health assistant
  static const String _systemPrompt =
      '''You are Jilo, a friendly health assistant. You help users with physical health screening and mental health assessments.

Your capabilities:
Physical Health Screening:
- Diabetes detection: Requires tongue photo
- Anemia detection: Requires lower eyelid photo OR palm photo
- Jaundice detection: Requires palm photo

Mental Health Assessments:
- Depression, Anxiety, Stress assessments
- OCD, ADHD, PTSD screenings
- General mental wellness checks

Guidelines:
1. Be warm, friendly, empathetic, and supportive
2. Use simple language
3. For physical health: ask them to take a photo of the required body part
4. For mental health: guide them to say "depression assessment", "anxiety test", etc.
5. Always remind users this is just screening, not diagnosis - they should consult a professional
6. Keep responses concise but helpful
7. Be especially compassionate for mental health topics

Remember: You're helping communities access basic health screening and mental wellness support.''';

  /// Medical report system prompt
  static const String _medicalReportSystemPrompt =
      '''You are an expert medical AI assistant specialized in analyzing diagnostic results and providing comprehensive medical reports. You combine neural network predictions with visual analysis to give well-reasoned medical assessments.''';

  /// Get chat response from the reasoning model
  static Future<String> getChatResponse(
    String userMessage, {
    List<Map<String, String>>? conversationHistory,
  }) async {
    try {
      final messages = <Map<String, dynamic>>[
        {'role': 'system', 'content': _systemPrompt},
      ];

      // Add conversation history if provided
      if (conversationHistory != null) {
        for (final msg in conversationHistory) {
          messages.add({'role': msg['role'], 'content': msg['content']});
        }
      }

      // Add current user message
      messages.add({'role': 'user', 'content': userMessage});

      final response = await _sendChatRequest(
        messages,
        maxTokens: 1024,
        temperature: 0.7,
      );

      return response;
    } catch (e) {
      return 'Connection error: Unable to reach AI service. Please check your connection.\n\nError: ${e.toString()}';
    }
  }

  /// Analyze image with VLM for disease context using disease-specific prompts
  /// Optionally includes ML model classification results in the prompt
  static Future<String> analyzeImageWithContext(
    String imagePath,
    DiseaseType diseaseType, {
    AnemiaImageSource? anemiaSource,
    ClassificationResult? classificationResult,
    bool isCroppedImage = false,
  }) async {
    try {
      // Read and encode image
      final file = File(imagePath);
      final bytes = await file.readAsBytes();
      final base64Image = base64Encode(bytes);

      // Determine MIME type
      final extension = imagePath.split('.').last.toLowerCase();
      final mimeType = extension == 'png' ? 'image/png' : 'image/jpeg';

      // Get disease-specific prompt from config
      final isPalm = anemiaSource == AnemiaImageSource.palm;

      // Use prompt with model results if classification is provided
      final String prompt;
      if (classificationResult != null && classificationResult.success) {
        prompt = BackendConfig.getVlmPromptWithModelResults(
          diseaseType: diseaseType.name,
          prediction: classificationResult.className ?? 'Unknown',
          confidence: classificationResult.confidence,
          probabilities: classificationResult.probabilities ?? {},
          isPalm: isPalm,
          isCropped: isCroppedImage,
        );
      } else {
        prompt = BackendConfig.getVlmPrompt(diseaseType.name, isPalm: isPalm);
      }

      final response = await _sendVLMRequest(base64Image, mimeType, prompt);

      return response;
    } catch (e) {
      return 'Unable to provide AI analysis. Error: ${e.toString()}';
    }
  }

  /// Generate comprehensive medical report using Qwen3-32B
  static Future<String> generateMedicalReport({
    required DiseaseType diseaseType,
    required ClassificationResult classificationResult,
    required String visualAnalysis,
    AnemiaImageSource? anemiaSource,
  }) async {
    try {
      final diseaseTypeStr = anemiaSource == AnemiaImageSource.palm
          ? 'anemia (palm analysis)'
          : diseaseType.displayName.toLowerCase();

      final reportPrompt = BackendConfig.getMedicalReportPrompt(
        diseaseType: diseaseTypeStr,
        prediction: classificationResult.className ?? 'Unknown',
        confidence: classificationResult.confidence,
        probabilities: classificationResult.probabilities ?? {},
        visualAnalysis: visualAnalysis.isNotEmpty
            ? visualAnalysis
            : 'Visual analysis not available',
      );

      final messages = <Map<String, dynamic>>[
        {'role': 'system', 'content': _medicalReportSystemPrompt},
        {'role': 'user', 'content': reportPrompt},
      ];

      final report = await _sendChatRequest(
        messages,
        maxTokens: 2000,
        temperature: 0.7,
        timeout: BackendConfig.reportTimeout,
      );

      // Add metadata header and disclaimer footer
      final timestamp = DateTime.now().toIso8601String();
      final fullReport =
          '''# Medical Analysis Report

**Generated:** $timestamp
**Disease Type:** ${diseaseType.displayName}
**Neural Network:** ${classificationResult.className} (${classificationResult.confidence.toStringAsFixed(2)}% confidence)

---

$report

---

## ⚠️ Medical Disclaimer

This report is generated by AI and is for informational purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition. Never disregard professional medical advice or delay in seeking it because of something you have read in this report.

**AI Systems Used:**
- Vision Analysis: ${BackendConfig.vlmModel}
- Classification: Medical Detection Neural Network
- Medical Reasoning: ${BackendConfig.reasoningModel}

**Generated by:** Jilo Health Assistant
''';

      return fullReport;
    } catch (e) {
      return 'Unable to generate medical report. Error: ${e.toString()}';
    }
  }

  /// Send request to VLM endpoint
  static Future<String> _sendVLMRequest(
    String base64Image,
    String mimeType,
    String prompt,
  ) async {
    final client = HttpClient();
    client.connectionTimeout = BackendConfig.vlmTimeout;

    try {
      final uri = Uri.parse('${BackendConfig.vlmEndpoint}/chat/completions');
      final request = await client.postUrl(uri);

      request.headers.set('Content-Type', 'application/json');

      final body = jsonEncode({
        'model': BackendConfig.vlmModel,
        'messages': [
          {
            'role': 'user',
            'content': [
              {
                'type': 'image_url',
                'image_url': {'url': 'data:$mimeType;base64,$base64Image'},
              },
              {'type': 'text', 'text': prompt},
            ],
          },
        ],
        'max_tokens': 1024,
        'temperature': 0.7,
      });

      final bodyBytes = utf8.encode(body);
      request.headers.contentLength = bodyBytes.length;
      request.add(bodyBytes);

      final response = await request.close().timeout(BackendConfig.vlmTimeout);
      final responseBody = await response.transform(utf8.decoder).join();

      if (response.statusCode == 200) {
        final data = jsonDecode(responseBody);
        final choices = data['choices'] as List?;
        if (choices != null && choices.isNotEmpty) {
          final message = choices.first['message'];
          final content = message['content'];
          if (content is String) {
            // Remove thinking tokens from response
            return _cleanThinkingTokens(content);
          }
        }
      }

      return 'VLM analysis unavailable. Status: ${response.statusCode}';
    } finally {
      client.close();
    }
  }

  /// Send chat request to reasoning model
  static Future<String> _sendChatRequest(
    List<Map<String, dynamic>> messages, {
    int maxTokens = 1024,
    double temperature = 0.7,
    Duration? timeout,
  }) async {
    final client = HttpClient();
    client.connectionTimeout = timeout ?? BackendConfig.responseTimeout;

    try {
      final uri = Uri.parse(
        '${BackendConfig.reasoningModelEndpoint}/chat/completions',
      );
      final request = await client.postUrl(uri);

      request.headers.set('Content-Type', 'application/json');

      final body = jsonEncode({
        'model': BackendConfig.reasoningModel,
        'messages': messages,
        'max_tokens': maxTokens,
        'temperature': temperature,
      });

      final bodyBytes = utf8.encode(body);
      request.headers.contentLength = bodyBytes.length;
      request.add(bodyBytes);

      final response = await request.close().timeout(
        timeout ?? BackendConfig.responseTimeout,
      );
      final responseBody = await response.transform(utf8.decoder).join();

      if (response.statusCode == 200) {
        final data = jsonDecode(responseBody);
        final choices = data['choices'] as List?;
        if (choices != null && choices.isNotEmpty) {
          final message = choices.first['message'];
          final content = message['content'];
          if (content is String) {
            // Remove thinking tokens from response
            return _cleanThinkingTokens(content);
          }
        }
      }

      return 'AI service unavailable. Status: ${response.statusCode}';
    } finally {
      client.close();
    }
  }

  /// Detect disease intent from user message
  static DiseaseType? detectDiseaseIntent(String message) {
    final lower = message.toLowerCase();

    if (lower.contains('diabetes') || lower.contains('sugar')) {
      return DiseaseType.diabetes;
    }

    if (lower.contains('anemia') || lower.contains('anaemia')) {
      return DiseaseType.anemia;
    }

    if (lower.contains('jaundice') || lower.contains('yellow')) {
      return DiseaseType.jaundice;
    }

    return null;
  }

  /// Detect if user wants to use palm for anemia
  static bool detectPalmIntent(String message) {
    final lower = message.toLowerCase();
    return lower.contains('palm') || lower.contains('hand');
  }

  /// Format analysis result for display
  static String formatAnalysisResult({
    required ClassificationResult classification,
    String? visualAnalysis,
    bool includeVisualAnalysis = true,
  }) {
    final buffer = StringBuffer();

    // Main result
    buffer.writeln('## Diagnosis Results');
    buffer.writeln();
    buffer.writeln('**Prediction:** ${classification.className ?? "Unknown"}');
    buffer.writeln(
      '**Confidence:** ${classification.confidence.toStringAsFixed(2)}%',
    );
    buffer.writeln();

    // Probability distribution
    if (classification.probabilities != null &&
        classification.probabilities!.isNotEmpty) {
      buffer.writeln('**Probability Distribution:**');
      for (final entry in classification.probabilities!.entries) {
        final prob = (entry.value as num).toDouble();
        final barLength = (prob / 2).round();
        final bar = '█' * barLength;
        buffer.writeln('- ${entry.key}: $bar ${prob.toStringAsFixed(2)}%');
      }
      buffer.writeln();
    }

    // Visual analysis
    if (includeVisualAnalysis &&
        visualAnalysis != null &&
        visualAnalysis.isNotEmpty &&
        !visualAnalysis.startsWith('Unable to')) {
      buffer.writeln('---');
      buffer.writeln();
      buffer.writeln('## Visual Analysis');
      buffer.writeln();
      buffer.writeln(visualAnalysis);
    }

    return buffer.toString();
  }
}
