/// Backend configuration for the health detection APIs
class BackendConfig {
  // Disease Detection Server
  static const String remoteServer = 'http://104.171.202.51';

  // LLM Server Configuration
  static const String llmServer = 'http://163.192.101.124';

  /// Reasoning Model - Qwen/Qwen3-32B (for medical reasoning and reports)
  /// OpenAI-compatible endpoint: http://163.192.101.124:8001/v1
  static const String reasoningModelEndpoint = '$llmServer:8001/v1';
  static const String reasoningModel = 'Qwen/Qwen3-32B';

  /// Vision Language Model - Qwen/Qwen2.5-VL-72B-Instruct (for image analysis)
  /// OpenAI-compatible endpoint: http://163.192.101.124:8000/v1
  static const String vlmEndpoint = '$llmServer:8000/v1';
  static const String vlmModel = 'Qwen/Qwen2.5-VL-72B-Instruct';

  // Service endpoints
  static const Map<String, String> endpoints = {
    'tongue_segmentation': '$remoteServer:8004',
    'palm_segmentation': '$remoteServer:8005',
    'lower_eye_segmentation': '$remoteServer:8002',
    'diabetes_detection': '$remoteServer:8000',
    'anemia_detection': '$remoteServer:8001',
    'palm_disease_detection': '$remoteServer:8003',
    'jaundice_detection': '$remoteServer:8006',
  };

  // Detection settings
  static const double confidenceThreshold = 80.0;
  static const int maxRetries = 3;
  static const Duration requestDelay = Duration(seconds: 1);
  static const Duration requestTimeout = Duration(seconds: 30);
  static const Duration responseTimeout = Duration(seconds: 90);
  static const Duration vlmTimeout = Duration(seconds: 60);
  static const Duration reportTimeout = Duration(seconds: 90);

  /// Use LLM for chat responses (runtime toggle)
  static bool useLLM = true;

  // Disease-specific prompts for Qwen VL
  static const Map<String, String> vlmPrompts = {
    'anemia_eye':
        '''Analyze this lower eyelid image for anemia detection. Focus on:
1. Conjunctiva color (pale pink/white indicates anemia, deep red/pink indicates normal)
2. Blood vessel visibility and density
3. Overall tissue color and appearance
4. Any pallor or discoloration
Provide a detailed medical description focusing on anemia-related visual indicators.''',

    'anemia_palm': '''Analyze this palm image for anemia detection. Focus on:
1. Palm color (pale/white indicates anemia, pink/red indicates normal)
2. Skin tone and pigmentation
3. Blood circulation indicators
4. Overall appearance and any pallor
Provide a detailed medical description focusing on anemia-related visual indicators in the palm.''',

    'diabetes': '''Analyze this tongue image for diabetes detection. Focus on:
1. Tongue color and coating
2. Surface texture and appearance
3. Any cracks, dryness, or unusual patterns
4. Coating thickness and color (white/yellow coating may indicate diabetes)
5. Overall moisture level
Provide a detailed medical description focusing on diabetes-related visual indicators.''',

    'jaundice': '''Analyze this palm image for jaundice detection. Focus on:
1. Yellow discoloration or tinge in the skin
2. Overall palm color (yellow indicates high bilirubin)
3. Skin tone and pigmentation changes
4. Any signs of bile pigmentation in palm creases
5. Comparison to normal pink/healthy palm color
Provide a detailed medical description focusing on jaundice-related visual indicators like yellowing of the skin.''',
  };

  /// Get VLM prompt for a specific disease and body part (without model results)
  static String getVlmPrompt(String diseaseType, {bool isPalm = false}) {
    if (diseaseType == 'anemia') {
      return isPalm ? vlmPrompts['anemia_palm']! : vlmPrompts['anemia_eye']!;
    }
    return vlmPrompts[diseaseType] ?? vlmPrompts['diabetes']!;
  }

  /// Get VLM prompt with ML model classification results included
  static String getVlmPromptWithModelResults({
    required String diseaseType,
    required String prediction,
    required double confidence,
    required Map<String, dynamic> probabilities,
    bool isPalm = false,
    bool isCropped = false,
  }) {
    final basePrompt = getVlmPrompt(diseaseType, isPalm: isPalm);
    final probStr = probabilities.entries
        .map((e) => '${e.key}: ${(e.value as num).toStringAsFixed(1)}%')
        .join(', ');

    final bodyPart = isPalm
        ? 'palm'
        : (diseaseType == 'anemia' ? 'lower eyelid/conjunctiva' : 'tongue');

    final imageNote = isCropped
        ? '**Note:** This image has been automatically cropped and segmented to focus on the $bodyPart region detected by our segmentation model.'
        : '';

    return '''$basePrompt

$imageNote

**ML Model Classification Results:**
- Prediction: $prediction
- Confidence: ${confidence.toStringAsFixed(1)}%
- Probability Distribution: $probStr

Based on the ${isCropped ? 'cropped ' : ''}image AND the model results above:
1. Describe what you observe in the ${isCropped ? 'segmented $bodyPart' : 'image'}
2. Indicate whether your visual observations align with or contradict the model prediction
3. Provide your assessment of the screening result''';
  }

  /// Medical report generation prompt template
  static String getMedicalReportPrompt({
    required String diseaseType,
    required String prediction,
    required double confidence,
    required Map<String, dynamic> probabilities,
    required String visualAnalysis,
  }) {
    return '''You are an expert medical AI assistant. Analyze the following information and provide a comprehensive medical assessment.

**Disease Type:** ${diseaseType[0].toUpperCase()}${diseaseType.substring(1)}

**Neural Network Classification Result:**
- Prediction: $prediction
- Confidence: ${confidence.toStringAsFixed(2)}%
- Probability Distribution: ${probabilities.entries.map((e) => '${e.key}: ${e.value}%').join(', ')}

**Visual Analysis from Medical Image:**
$visualAnalysis

**Your Task:**
Based on the above information, provide a comprehensive medical report that includes:

1. **Disease Verification**: Critically analyze whether the neural network prediction aligns with the visual analysis. Consider if there are any contradictions or confirmations between the two sources.

2. **Severity Assessment**: If the disease is present, assess its severity level (Mild/Moderate/Severe/Critical) based on:
   - Classification confidence
   - Visual indicators described
   - Typical medical criteria for $diseaseType

3. **Medical Reasoning**: Provide detailed medical reasoning explaining:
   - Why you agree or disagree with the classification
   - Which visual features support or contradict the diagnosis
   - Confidence level in your assessment

4. **Recommendations**: Provide specific recommendations including:
   - Lifestyle modifications
   - Dietary recommendations
   - Over-the-counter remedies (if applicable)
   - Prescription medication suggestions (if needed)
   - When to seek immediate medical attention

5. **Doctor Consultation**: Clearly state if the patient should:
   - Monitor at home
   - Schedule a routine checkup
   - Seek medical attention soon
   - Seek IMMEDIATE medical attention (if critical)

**IMPORTANT:**
- Be thorough but concise
- Use medical terminology but explain it
- Provide evidence-based reasoning
- If critical, emphasize urgency
- Include disclaimers about AI limitations

**Format your response as a detailed markdown report with clear sections.**''';
  }
}
