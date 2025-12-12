import '../models/disease_type.dart';

/// Response from the chat bot
class BotResponse {
  final String message;
  final DiseaseType? diseaseType;

  BotResponse({required this.message, this.diseaseType});
}

/// Simple rule-based chat bot service
class ChatBotService {
  /// Process user message and generate bot response
  static BotResponse processMessage(String text) {
    final lowerText = text.toLowerCase();

    // Diabetes check
    if (lowerText.contains('diabetes') || lowerText.contains('sugar')) {
      return BotResponse(
        message:
            '🩺 Diabetes Check\n\n'
            'For diabetes detection, I need a photo of your tongue.\n\n'
            '📸 Please:\n'
            '1. Stick your tongue out fully\n'
            '2. Ensure good lighting\n'
            '3. Tap the camera button below',
        diseaseType: DiseaseType.diabetes,
      );
    }

    // Anemia check
    if (lowerText.contains('anemia') || lowerText.contains('anaemia')) {
      return BotResponse(
        message:
            '🩸 Anemia Check\n\n'
            'For anemia detection, I can use:\n'
            '• Lower eyelid photo\n'
            '• Palm photo\n\n'
            '📸 For eye image:\n'
            '1. Pull down your lower eyelid gently\n'
            '2. Ensure good lighting\n\n'
            '📸 For palm image:\n'
            '1. Keep palm flat and open\n'
            '2. Ensure good lighting\n\n'
            'Tap the camera button below.',
        diseaseType: DiseaseType.anemia,
      );
    }

    // Jaundice check
    if (lowerText.contains('jaundice') || lowerText.contains('yellow')) {
      return BotResponse(
        message:
            '🟡 Jaundice Check\n\n'
            'For jaundice detection, I need a photo of your palm.\n\n'
            '📸 Please:\n'
            '1. Keep your palm flat and open\n'
            '2. Ensure good lighting\n'
            '3. Tap the camera button below',
        diseaseType: DiseaseType.jaundice,
      );
    }

    // Greetings
    if (lowerText.contains('hello') || lowerText.contains('hi')) {
      return BotResponse(
        message:
            '🙏 Hello! How can I assist you with your health today?\n\n'
            'Say "diabetes", "anemia", or "jaundice" to start a health check.',
      );
    }

    // Help
    if (lowerText.contains('help')) {
      return BotResponse(
        message:
            '📋 I can help with:\n\n'
            '**Physical Health Screening:**\n'
            '• Diabetes - Say "diabetes" (tongue photo)\n'
            '• Anemia - Say "anemia" (eye or palm photo)\n'
            '• Jaundice - Say "jaundice" (palm photo)\n\n'
            '**Mental Health Assessments:**\n'
            '• Say "depression assessment"\n'
            '• Say "anxiety test"\n'
            '• Say "stress assessment"\n'
            '• Say "ADHD screening"\n'
            '• Or any mental health concern!\n\n'
            'Just tell me what you need!',
      );
    }

    // Mental health assessment
    if (lowerText.contains('mental') ||
        lowerText.contains('depress') ||
        lowerText.contains('anxiety') ||
        lowerText.contains('stress') ||
        lowerText.contains('ocd') ||
        lowerText.contains('adhd')) {
      return BotResponse(
        message:
            '🧠 Mental Health Assessment\n\n'
            'I can help you with a mental health screening. Available assessments:\n\n'
            '• Depression\n'
            '• Anxiety\n'
            '• Stress\n'
            '• OCD\n'
            '• ADHD\n'
            '• And more!\n\n'
            'Just say something like "I want a depression assessment" or "check my anxiety levels".',
      );
    }

    // Thanks
    if (lowerText.contains('thank')) {
      return BotResponse(
        message:
            '🙏 You\'re welcome! Take care of your health.\n\n'
            'If you need another check, just let me know.',
      );
    }

    // Default response
    return BotResponse(
      message:
          '🤔 I can help detect these conditions:\n\n'
          '• Diabetes - tongue photo\n'
          '• Anemia - eye or palm photo\n'
          '• Jaundice - palm photo\n\n'
          'Please type the condition name to begin.',
    );
  }

  /// Get the welcome message
  static String get welcomeMessage {
    return 'Hello! 🙏 I am Jilo, your health assistant.\n\n'
        '**Physical Health Screening:**\n'
        '• Diabetes (tongue photo)\n'
        '• Anemia (eye or palm photo)\n'
        '• Jaundice (palm photo)\n\n'
        '**Mental Health Assessments:**\n'
        '• Depression, Anxiety, Stress\n'
        '• OCD, ADHD, and more\n\n'
        'How can I help you today?';
  }
}
