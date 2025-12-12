/// Types of mental health assessments available
enum AssessmentType {
  depression,
  anxiety,
  ocd,
  adhd,
  stress,
  bipolar,
  ptsd,
  socialAnxiety,
  general,
}

extension AssessmentTypeExtension on AssessmentType {
  String get displayName {
    switch (this) {
      case AssessmentType.depression:
        return 'Depression';
      case AssessmentType.anxiety:
        return 'Anxiety';
      case AssessmentType.ocd:
        return 'OCD';
      case AssessmentType.adhd:
        return 'ADHD';
      case AssessmentType.stress:
        return 'Stress';
      case AssessmentType.bipolar:
        return 'Bipolar Disorder';
      case AssessmentType.ptsd:
        return 'PTSD';
      case AssessmentType.socialAnxiety:
        return 'Social Anxiety';
      case AssessmentType.general:
        return 'General Mental Health';
    }
  }

  String get description {
    switch (this) {
      case AssessmentType.depression:
        return 'Assesses symptoms of depression including mood, energy, sleep, and interest levels';
      case AssessmentType.anxiety:
        return 'Evaluates anxiety symptoms including worry, nervousness, and physical symptoms';
      case AssessmentType.ocd:
        return 'Screens for obsessive thoughts and compulsive behaviors';
      case AssessmentType.adhd:
        return 'Assesses attention, focus, hyperactivity, and impulsivity';
      case AssessmentType.stress:
        return 'Measures current stress levels and coping ability';
      case AssessmentType.bipolar:
        return 'Screens for mood swings between depression and mania';
      case AssessmentType.ptsd:
        return 'Evaluates trauma-related symptoms and responses';
      case AssessmentType.socialAnxiety:
        return 'Assesses fear and anxiety in social situations';
      case AssessmentType.general:
        return 'A broad assessment of overall mental wellbeing';
    }
  }

  String get emoji {
    switch (this) {
      case AssessmentType.depression:
        return '😔';
      case AssessmentType.anxiety:
        return '😰';
      case AssessmentType.ocd:
        return '🔄';
      case AssessmentType.adhd:
        return '🎯';
      case AssessmentType.stress:
        return '😫';
      case AssessmentType.bipolar:
        return '🎭';
      case AssessmentType.ptsd:
        return '💔';
      case AssessmentType.socialAnxiety:
        return '👥';
      case AssessmentType.general:
        return '🧠';
    }
  }
}

/// A single question in the assessment
class AssessmentQuestion {
  final int index;
  final String question;
  final String? category; // e.g., "mood", "sleep", "energy"
  String? userResponse;
  int? score; // 0-10 scale
  String? aiReasoning; // AI's reasoning for the score

  AssessmentQuestion({
    required this.index,
    required this.question,
    this.category,
    this.userResponse,
    this.score,
    this.aiReasoning,
  });

  bool get isAnswered => userResponse != null && score != null;

  Map<String, dynamic> toJson() => {
    'index': index,
    'question': question,
    'category': category,
    'userResponse': userResponse,
    'score': score,
    'aiReasoning': aiReasoning,
  };

  factory AssessmentQuestion.fromJson(Map<String, dynamic> json) {
    return AssessmentQuestion(
      index: json['index'] as int,
      question: json['question'] as String,
      category: json['category'] as String?,
      userResponse: json['userResponse'] as String?,
      score: json['score'] as int?,
      aiReasoning: json['aiReasoning'] as String?,
    );
  }
}

/// The complete assessment with all questions and results
class MentalHealthAssessment {
  final AssessmentType type;
  final DateTime startedAt;
  DateTime? completedAt;
  List<AssessmentQuestion> questions;
  int currentQuestionIndex;
  String? finalReport;
  int? totalScore;
  String? severityLevel;

  MentalHealthAssessment({
    required this.type,
    DateTime? startedAt,
    this.completedAt,
    List<AssessmentQuestion>? questions,
    this.currentQuestionIndex = 0,
    this.finalReport,
    this.totalScore,
    this.severityLevel,
  }) : startedAt = startedAt ?? DateTime.now(),
       questions = questions ?? [];

  bool get isComplete =>
      questions.isNotEmpty && currentQuestionIndex >= questions.length;

  bool get hasQuestions => questions.isNotEmpty;

  AssessmentQuestion? get currentQuestion =>
      currentQuestionIndex < questions.length
      ? questions[currentQuestionIndex]
      : null;

  int get answeredCount => questions.where((q) => q.isAnswered).length;

  int get totalQuestions => questions.length;

  double get progress =>
      totalQuestions > 0 ? answeredCount / totalQuestions : 0.0;

  /// Calculate average score from all answered questions
  double get averageScore {
    final answered = questions.where((q) => q.score != null).toList();
    if (answered.isEmpty) return 0.0;
    final total = answered.fold<int>(0, (sum, q) => sum + q.score!);
    return total / answered.length;
  }

  /// Get severity level based on average score (0-10 scale)
  String getSeverityFromScore(double avgScore) {
    if (avgScore <= 2) return 'Minimal';
    if (avgScore <= 4) return 'Mild';
    if (avgScore <= 6) return 'Moderate';
    if (avgScore <= 8) return 'Moderately Severe';
    return 'Severe';
  }

  void addQuestion(AssessmentQuestion question) {
    questions.add(question);
  }

  void answerCurrentQuestion(String response, int score, String? reasoning) {
    if (currentQuestion != null) {
      currentQuestion!.userResponse = response;
      currentQuestion!.score = score;
      currentQuestion!.aiReasoning = reasoning;
      currentQuestionIndex++;
    }
  }

  void complete(String report, int total, String severity) {
    completedAt = DateTime.now();
    finalReport = report;
    totalScore = total;
    severityLevel = severity;
  }

  Map<String, dynamic> toJson() => {
    'type': type.name,
    'startedAt': startedAt.toIso8601String(),
    'completedAt': completedAt?.toIso8601String(),
    'questions': questions.map((q) => q.toJson()).toList(),
    'currentQuestionIndex': currentQuestionIndex,
    'finalReport': finalReport,
    'totalScore': totalScore,
    'severityLevel': severityLevel,
  };
}
