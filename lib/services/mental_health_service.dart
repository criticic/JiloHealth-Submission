import 'dart:convert';
import 'dart:io';
import '../config/backend_config.dart';
import '../models/mental_health_assessment.dart';

/// Service for mental health assessments using AI
class MentalHealthService {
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

  /// Use LLM to detect if user wants a mental health assessment and which type
  static Future<AssessmentType?> detectAssessmentIntent(String message) async {
    try {
      final prompt =
          '''Analyze this user message and determine if they want a mental health assessment/screening.

User message: "$message"

Available assessment types:
- depression: For feelings of sadness, hopelessness, low mood, loss of interest
- anxiety: For worry, nervousness, fear, panic
- ocd: For obsessive thoughts, compulsive behaviors, rituals
- adhd: For attention problems, hyperactivity, focus issues, impulsivity
- stress: For stress, overwhelm, burnout, pressure
- bipolar: For mood swings, mania, alternating highs and lows
- ptsd: For trauma, flashbacks, nightmares, traumatic experiences
- socialAnxiety: For fear of social situations, embarrassment, social phobia
- general: For general mental health check, wellbeing, or unclear specific condition

If the user is asking for or expressing interest in a mental health assessment, screening, test, or evaluation, return the most appropriate type.
If the user is just chatting, asking questions, or not requesting an assessment, return "none".

Return ONLY valid JSON with this exact format:
{"wants_assessment": true/false, "type": "<type or none>", "confidence": <0.0-1.0>}

Analyze now:''';

      final response = await _sendRequest(prompt, maxTokens: 100);
      final jsonStr = _extractJson(response);
      final json = jsonDecode(jsonStr);

      final wantsAssessment = json['wants_assessment'] == true;
      final typeStr = json['type'] as String?;
      final confidence = (json['confidence'] as num?)?.toDouble() ?? 0.0;

      // Only trigger if confident enough
      if (!wantsAssessment ||
          confidence < 0.6 ||
          typeStr == null ||
          typeStr == 'none') {
        return null;
      }

      // Map string to enum
      return _stringToAssessmentType(typeStr);
    } catch (e) {
      // Fallback to simple keyword detection if LLM fails
      return _fallbackDetection(message);
    }
  }

  /// Convert string to AssessmentType enum
  static AssessmentType? _stringToAssessmentType(String type) {
    switch (type.toLowerCase()) {
      case 'depression':
        return AssessmentType.depression;
      case 'anxiety':
        return AssessmentType.anxiety;
      case 'ocd':
        return AssessmentType.ocd;
      case 'adhd':
        return AssessmentType.adhd;
      case 'stress':
        return AssessmentType.stress;
      case 'bipolar':
        return AssessmentType.bipolar;
      case 'ptsd':
        return AssessmentType.ptsd;
      case 'socialanxiety':
      case 'social_anxiety':
        return AssessmentType.socialAnxiety;
      case 'general':
        return AssessmentType.general;
      default:
        return null;
    }
  }

  /// Fallback keyword-based detection if LLM fails
  static AssessmentType? _fallbackDetection(String message) {
    final lower = message.toLowerCase();

    // Check if it seems like an assessment request
    final wantsAssessment =
        (lower.contains('assess') ||
            lower.contains('test') ||
            lower.contains('check') ||
            lower.contains('screen') ||
            lower.contains('evaluate')) &&
        (lower.contains('mental') ||
            lower.contains('depress') ||
            lower.contains('anxiety') ||
            lower.contains('stress'));

    if (!wantsAssessment) return null;

    if (lower.contains('depress')) return AssessmentType.depression;
    if (lower.contains('anxiety') || lower.contains('anxious'))
      return AssessmentType.anxiety;
    if (lower.contains('ocd')) return AssessmentType.ocd;
    if (lower.contains('adhd')) return AssessmentType.adhd;
    if (lower.contains('stress')) return AssessmentType.stress;
    if (lower.contains('bipolar')) return AssessmentType.bipolar;
    if (lower.contains('ptsd') || lower.contains('trauma'))
      return AssessmentType.ptsd;
    if (lower.contains('social')) return AssessmentType.socialAnxiety;

    return AssessmentType.general;
  }

  /// Generate assessment questions using AI
  static Future<List<AssessmentQuestion>> generateQuestions(
    AssessmentType type, {
    int questionCount = 5,
  }) async {
    try {
      final prompt =
          '''Generate exactly $questionCount screening questions for a ${type.displayName} assessment.

Requirements:
1. Questions should be clear, empathetic, and non-judgmental
2. Cover different aspects/symptoms of ${type.displayName}
3. Questions should be answerable in natural language (not yes/no)
4. Each question should help assess severity on a 0-10 scale
5. Include a category for each question (e.g., "mood", "sleep", "energy", "thoughts", "behavior", "physical", "social")

Return ONLY a valid JSON array with this exact format, no other text:
[
  {"index": 1, "question": "How would you describe your mood over the past two weeks?", "category": "mood"},
  {"index": 2, "question": "...", "category": "..."}
]

Generate questions now:''';

      final response = await _sendRequest(prompt);

      // Parse JSON response
      final jsonStr = _extractJson(response);
      final List<dynamic> jsonList = jsonDecode(jsonStr);

      return jsonList
          .map(
            (json) => AssessmentQuestion.fromJson({
              'index': json['index'] as int,
              'question': json['question'] as String,
              'category': json['category'] as String?,
            }),
          )
          .toList();
    } catch (e) {
      // Return default questions if AI fails
      return _getDefaultQuestions(type);
    }
  }

  /// Analyze all responses together and generate text report
  static Future<String> analyzeAllResponses(
    MentalHealthAssessment assessment,
  ) async {
    try {
      // Build Q&A summary
      final qaSummary = assessment.questions
          .map(
            (q) =>
                'Q${q.index}: ${q.question}\nAnswer: ${q.userResponse ?? 'No response'}',
          )
          .join('\n\n');

      final prompt =
          '''You are a compassionate mental health professional. Analyze the following responses from a ${assessment.type.displayName} screening.

**Responses:**
$qaSummary

**Your Task:**
Provide a supportive, empathetic assessment report that includes:

1. **Summary**: Brief overview of what you observed from the responses
2. **Key Observations**: Main patterns or concerns noticed  
3. **Severity Level**: Indicate if symptoms appear Minimal, Mild, Moderate, or Severe
4. **Strengths**: Any positive aspects or coping mechanisms noted
5. **Recommendations**:
   - Self-help strategies they can try
   - Lifestyle changes that might help
   - When they should consider seeking professional help
6. **Encouraging Message**: A compassionate closing note

Be warm, supportive, and non-judgmental. Use clear, simple language.
Write naturally as a caring professional would - do NOT use JSON format.''';

      final response = await _sendRequest(prompt, maxTokens: 2000);

      // Build full report with header and disclaimer
      final fullReport =
          '''# ${assessment.type.emoji} ${assessment.type.displayName} Assessment Report

**Date:** ${DateTime.now().toString().split('.')[0]}
**Questions Answered:** ${assessment.totalQuestions}

---

$response

---

## Disclaimer

This assessment is a screening tool only and is NOT a medical diagnosis. It uses AI to analyze your responses and provide general guidance. Mental health conditions can only be properly diagnosed by qualified healthcare professionals.

If you are in crisis or having thoughts of self-harm, please contact emergency services or a crisis helpline immediately.

**Assessment powered by:** Jilo Health Assistant
''';

      return fullReport;
    } catch (e) {
      return _generateFallbackReport(assessment);
    }
  }

  /// Generate final assessment report (legacy - now uses analyzeAllResponses)
  static Future<String> generateReport(
    MentalHealthAssessment assessment,
  ) async {
    try {
      // Build summary of all Q&A with scores
      final qaSummary = assessment.questions
          .map(
            (q) =>
                '''
Question ${q.index}: ${q.question}
Category: ${q.category ?? 'general'}
Response: ${q.userResponse}
Score: ${q.score}/10
AI Analysis: ${q.aiReasoning}
''',
          )
          .join('\n---\n');

      final avgScore = assessment.averageScore;
      final severity = assessment.getSeverityFromScore(avgScore);

      final prompt =
          '''You are a compassionate mental health professional. Generate a comprehensive assessment report based on the following ${assessment.type.displayName} screening results.

Assessment Type: ${assessment.type.displayName}
Total Questions: ${assessment.totalQuestions}
Average Score: ${avgScore.toStringAsFixed(1)}/10
Calculated Severity: $severity

Individual Responses:
$qaSummary

Generate a detailed, empathetic report that includes:

1. **Summary**: Brief overview of the assessment results
2. **Key Findings**: Main areas of concern based on responses
3. **Severity Assessment**: Explain what the $severity level means
4. **Strengths Noted**: Any positive aspects from responses
5. **Recommendations**: 
   - Self-help strategies
   - Lifestyle suggestions
   - When to seek professional help
6. **Resources**: Types of professionals or resources that could help
7. **Important Note**: Remind this is a screening tool, not a diagnosis

Be empathetic, supportive, and non-alarmist. Use clear, accessible language.
Format the report in clean markdown.''';

      final report = await _sendRequest(prompt, maxTokens: 2000);

      // Add header and disclaimer
      final fullReport =
          '''# ${assessment.type.emoji} ${assessment.type.displayName} Assessment Report

**Date:** ${DateTime.now().toString().split('.')[0]}
**Questions Answered:** ${assessment.answeredCount}/${assessment.totalQuestions}
**Average Score:** ${avgScore.toStringAsFixed(1)}/10
**Severity Level:** $severity

---

$report

---

## Disclaimer

This assessment is a screening tool only and is NOT a medical diagnosis. It uses AI to analyze your responses and provide general guidance. Mental health conditions can only be properly diagnosed by qualified healthcare professionals.

If you are in crisis or having thoughts of self-harm, please contact emergency services or a crisis helpline immediately.

**Assessment powered by:** Jilo Health Assistant
''';

      return fullReport;
    } catch (e) {
      return _generateFallbackReport(assessment);
    }
  }

  /// Send request to LLM
  static Future<String> _sendRequest(
    String prompt, {
    int maxTokens = 2000,
  }) async {
    final client = HttpClient();
    client.connectionTimeout = BackendConfig.responseTimeout;

    try {
      final uri = Uri.parse(
        '${BackendConfig.reasoningModelEndpoint}/chat/completions',
      );
      final request = await client.postUrl(uri);

      request.headers.set('Content-Type', 'application/json');

      final body = jsonEncode({
        'model': BackendConfig.reasoningModel,
        'messages': [
          {
            'role': 'system',
            'content':
                'You are a compassionate mental health screening assistant. Always respond with valid JSON when asked for JSON format. Be empathetic and supportive.',
          },
          {'role': 'user', 'content': prompt},
        ],
        'max_tokens': maxTokens,
        'temperature': 0.7,
      });

      final bodyBytes = utf8.encode(body);
      request.headers.contentLength = bodyBytes.length;
      request.add(bodyBytes);

      final response = await request.close().timeout(
        BackendConfig.responseTimeout,
      );
      final responseBody = await response.transform(utf8.decoder).join();

      if (response.statusCode == 200) {
        final data = jsonDecode(responseBody);
        final choices = data['choices'] as List?;
        if (choices != null && choices.isNotEmpty) {
          final message = choices.first['message'];
          final content = message['content'];
          if (content is String) {
            return _cleanThinkingTokens(content);
          }
        }
      }

      throw Exception('Failed to get response: ${response.statusCode}');
    } finally {
      client.close();
    }
  }

  /// Extract JSON from response text
  static String _extractJson(String text) {
    // Try to find JSON array or object
    final arrayMatch = RegExp(r'\[[\s\S]*\]').firstMatch(text);
    if (arrayMatch != null) {
      return arrayMatch.group(0)!;
    }

    final objectMatch = RegExp(r'\{[\s\S]*\}').firstMatch(text);
    if (objectMatch != null) {
      return objectMatch.group(0)!;
    }

    return text;
  }

  /// Default questions if AI generation fails (5 questions max)
  static List<AssessmentQuestion> _getDefaultQuestions(AssessmentType type) {
    switch (type) {
      case AssessmentType.depression:
        return [
          AssessmentQuestion(
            index: 1,
            question:
                'How would you describe your mood over the past two weeks?',
            category: 'mood',
          ),
          AssessmentQuestion(
            index: 2,
            question: 'How has your energy level been lately?',
            category: 'energy',
          ),
          AssessmentQuestion(
            index: 3,
            question: 'How well have you been sleeping recently?',
            category: 'sleep',
          ),
          AssessmentQuestion(
            index: 4,
            question:
                'How interested have you felt in activities you usually enjoy?',
            category: 'interest',
          ),
          AssessmentQuestion(
            index: 5,
            question: 'How hopeful do you feel about the future?',
            category: 'outlook',
          ),
        ];
      case AssessmentType.anxiety:
        return [
          AssessmentQuestion(
            index: 1,
            question: 'How often do you feel nervous or anxious?',
            category: 'frequency',
          ),
          AssessmentQuestion(
            index: 2,
            question: 'How would you describe your worry levels?',
            category: 'worry',
          ),
          AssessmentQuestion(
            index: 3,
            question: 'How does anxiety affect your daily activities?',
            category: 'impact',
          ),
          AssessmentQuestion(
            index: 4,
            question:
                'Do you experience any physical symptoms like racing heart or sweating?',
            category: 'physical',
          ),
          AssessmentQuestion(
            index: 5,
            question: 'How well can you relax when you try to?',
            category: 'relaxation',
          ),
        ];
      default:
        return [
          AssessmentQuestion(
            index: 1,
            question:
                'How would you describe your overall mental state recently?',
            category: 'general',
          ),
          AssessmentQuestion(
            index: 2,
            question: 'How has your mood been over the past few weeks?',
            category: 'mood',
          ),
          AssessmentQuestion(
            index: 3,
            question: 'How well have you been sleeping?',
            category: 'sleep',
          ),
          AssessmentQuestion(
            index: 4,
            question: 'How would you rate your energy levels?',
            category: 'energy',
          ),
          AssessmentQuestion(
            index: 5,
            question: 'How do you cope with stress in your life?',
            category: 'coping',
          ),
        ];
    }
  }

  /// Generate fallback report if AI fails
  static String _generateFallbackReport(MentalHealthAssessment assessment) {
    final avgScore = assessment.averageScore;
    final severity = assessment.getSeverityFromScore(avgScore);

    return '''# ${assessment.type.emoji} ${assessment.type.displayName} Assessment Report

**Date:** ${DateTime.now().toString().split('.')[0]}
**Questions Answered:** ${assessment.answeredCount}/${assessment.totalQuestions}
**Average Score:** ${avgScore.toStringAsFixed(1)}/10
**Severity Level:** $severity

---

## Summary

Based on your responses, your ${assessment.type.displayName.toLowerCase()} symptoms appear to be at a **$severity** level.

## Score Breakdown

${assessment.questions.map((q) => '- **Q${q.index}** (${q.category}): ${q.score}/10').join('\n')}

## Recommendations

${_getRecommendations(severity)}

---

## Disclaimer

This assessment is a screening tool only and is NOT a medical diagnosis. Please consult a qualified healthcare professional for proper evaluation and treatment.

**Assessment powered by:** Jilo Health Assistant
''';
  }

  static String _getRecommendations(String severity) {
    switch (severity) {
      case 'Minimal':
        return '''Your symptoms appear minimal. Continue maintaining healthy habits:
- Regular exercise
- Good sleep hygiene
- Social connections
- Stress management techniques''';
      case 'Mild':
        return '''Consider these self-help strategies:
- Practice mindfulness or meditation
- Maintain regular physical activity
- Talk to trusted friends or family
- Monitor your symptoms over time''';
      case 'Moderate':
        return '''It may be helpful to:
- Consider speaking with a counselor or therapist
- Practice daily relaxation techniques
- Maintain a consistent routine
- Limit alcohol and caffeine''';
      case 'Moderately Severe':
        return '''We recommend:
- Scheduling an appointment with a mental health professional
- Speaking with your primary care doctor
- Building a support network
- Avoiding isolation''';
      default:
        return '''Please seek professional help:
- Contact a mental health professional soon
- Speak with your doctor immediately
- If in crisis, call a helpline
- Do not face this alone''';
    }
  }
}
