import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:speech_to_text/speech_to_text.dart' as stt;
import '../config/backend_config.dart';
import '../models/chat_message.dart';
import '../models/disease_type.dart';
import '../models/mental_health_assessment.dart';
import '../services/ai_service.dart';
import '../services/chat_bot_service.dart';
import '../services/health_service.dart';
import '../services/mental_health_service.dart';
import '../theme/app_theme.dart';
import '../widgets/chat_input.dart';
import '../widgets/message_bubble.dart';
import '../widgets/typing_indicator.dart';

/// Main chat screen for the health assistant
class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final TextEditingController _textController = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  final ImagePicker _picker = ImagePicker();
  final stt.SpeechToText _speech = stt.SpeechToText();

  final List<ChatMessage> _messages = [];
  final List<Map<String, String>> _conversationHistory = [];
  bool _isLoading = false;
  bool _isListening = false;
  bool _speechAvailable = false;
  DiseaseType? _currentDiseaseCheck;
  MentalHealthAssessment? _currentAssessment;

  @override
  void initState() {
    super.initState();
    _initSpeech();
    _resetChat();
  }

  /// Initialize speech recognition
  Future<void> _initSpeech() async {
    _speechAvailable = await _speech.initialize(
      onStatus: (status) {
        if (status == 'notListening' || status == 'done') {
          setState(() => _isListening = false);
        }
      },
      onError: (error) {
        setState(() => _isListening = false);
        _showSnackBar('Speech recognition error: ${error.errorMsg}');
      },
    );
  }

  /// Reset chat to initial state
  void _resetChat() {
    setState(() {
      _messages.clear();
      _conversationHistory.clear();
      _currentDiseaseCheck = null;
      _currentAssessment = null;
      _isLoading = false;
      _textController.clear();
      _messages.add(ChatMessage.botText(ChatBotService.welcomeMessage));
    });
  }

  /// Show reset confirmation dialog
  void _showResetDialog() {
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
        title: const Row(
          children: [
            Icon(Icons.refresh, color: AppTheme.primaryColor),
            SizedBox(width: 8),
            Text('Reset Chat'),
          ],
        ),
        content: const Text(
          'Are you sure you want to start a new conversation? Current chat will be cleared.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Cancel'),
          ),
          ElevatedButton(
            onPressed: () {
              Navigator.pop(context);
              _resetChat();
              _showSnackBar('Chat reset successfully');
            },
            style: ElevatedButton.styleFrom(
              backgroundColor: AppTheme.primaryColor,
              foregroundColor: Colors.white,
            ),
            child: const Text('Reset'),
          ),
        ],
      ),
    );
  }

  /// Toggle speech recognition
  void _toggleListening() async {
    if (!_speechAvailable) {
      _showSnackBar('Speech recognition not available on this device');
      return;
    }

    if (_isListening) {
      await _speech.stop();
      setState(() => _isListening = false);
    } else {
      setState(() => _isListening = true);
      await _speech.listen(
        onResult: (result) {
          setState(() {
            _textController.text = result.recognizedWords;
          });
          // Auto-submit when speech is final
          if (result.finalResult && result.recognizedWords.isNotEmpty) {
            _handleSubmit(result.recognizedWords);
          }
        },
        listenFor: const Duration(seconds: 30),
        pauseFor: const Duration(seconds: 3),
        localeId: 'en_IN', // Indian English, supports Hindi words
      );
    }
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 300),
          curve: Curves.easeOut,
        );
      }
    });
  }

  Future<void> _handleSubmit(String text) async {
    if (text.trim().isEmpty) return;

    // Stop listening if active
    if (_isListening) {
      await _speech.stop();
      setState(() => _isListening = false);
    }

    _textController.clear();

    setState(() {
      _messages.add(ChatMessage.userText(text));
    });
    _scrollToBottom();

    // Add to conversation history
    _conversationHistory.add({'role': 'user', 'content': text});

    await _processUserMessage(text);
  }

  Future<void> _processUserMessage(String text) async {
    setState(() => _isLoading = true);

    // Check if user wants to cancel ongoing assessment
    if (_currentAssessment != null && 
        (text.toLowerCase().contains('cancel') || text.toLowerCase().contains('stop'))) {
      setState(() {
        _currentAssessment = null;
        _isLoading = false;
      });
      _addBotMessage('Assessment cancelled. How else can I help you?');
      return;
    }

    // If there's an ongoing assessment, process the answer
    if (_currentAssessment != null && _currentAssessment!.currentQuestion != null) {
      await _processAssessmentAnswer(text);
      return;
    }

    // Use LLM to detect if user wants a mental health assessment
    final assessmentType = await MentalHealthService.detectAssessmentIntent(text);
    if (assessmentType != null) {
      await _startAssessment(assessmentType);
      return;
    }

    String response;
    DiseaseType? diseaseType;

    // Check for disease intent
    diseaseType = AIService.detectDiseaseIntent(text);
    if (diseaseType != null) {
      _currentDiseaseCheck = diseaseType;
    }

    if (BackendConfig.useLLM) {
      // Use LLM for response
      response = await AIService.getChatResponse(
        text,
        conversationHistory:
            _conversationHistory.length > 1
                ? _conversationHistory.sublist(0, _conversationHistory.length - 1)
                : null,
      );
    } else {
      // Use rule-based response
      await Future.delayed(const Duration(milliseconds: 800));
      final botResponse = ChatBotService.processMessage(text);
      response = botResponse.message;
      diseaseType = botResponse.diseaseType;
      if (diseaseType != null) {
        _currentDiseaseCheck = diseaseType;
      }
    }

    // Add to conversation history
    _conversationHistory.add({'role': 'assistant', 'content': response});

    setState(() {
      _isLoading = false;
      _messages.add(ChatMessage.botText(
        response,
        awaitingImageFor: diseaseType,
      ));
    });
    _scrollToBottom();
  }

  /// Start a mental health assessment
  Future<void> _startAssessment(AssessmentType type) async {
    _addBotMessage(
      '${type.emoji} Starting ${type.displayName} Assessment\n\n'
      '${type.description}\n\n'
      'I will ask you 5 questions. Please answer honestly in your own words.\n'
      'Type "cancel" at any time to stop.\n\n'
      'Generating questions...',
    );
    _scrollToBottom();

    try {
      // Generate questions using AI
      final questions = await MentalHealthService.generateQuestions(type);

      _currentAssessment = MentalHealthAssessment(type: type);
      for (var q in questions) {
        _currentAssessment!.addQuestion(q);
      }

      setState(() => _isLoading = false);

      // Ask first question
      _askCurrentQuestion();
    } catch (e) {
      setState(() => _isLoading = false);
      _addBotMessage(
        '❌ Failed to start assessment. Please try again.\n\nError: ${e.toString()}',
      );
    }
  }

  /// Ask the current question in the assessment
  void _askCurrentQuestion() {
    if (_currentAssessment == null) return;

    final question = _currentAssessment!.currentQuestion;
    if (question == null) return;

    final progress = _currentAssessment!.currentQuestionIndex + 1;
    final total = _currentAssessment!.totalQuestions;

    _addBotMessage(
      '📋 Question $progress of $total\n\n'
      '**${question.question}**\n\n'
      '_Please share your thoughts openly. There are no right or wrong answers._',
    );
    _scrollToBottom();
  }

  /// Process an answer to the current assessment question
  Future<void> _processAssessmentAnswer(String answer) async {
    if (_currentAssessment == null || _currentAssessment!.currentQuestion == null) {
      setState(() => _isLoading = false);
      return;
    }

    // Just save the answer (no individual grading - we'll analyze all together at the end)
    _currentAssessment!.currentQuestion!.userResponse = answer;
    _currentAssessment!.currentQuestionIndex++;

    // Check if assessment is complete
    if (_currentAssessment!.isComplete) {
      await _completeAssessment();
    } else {
      setState(() => _isLoading = false);
      // Ask next question
      _askCurrentQuestion();
    }
  }

  /// Complete the assessment and generate report
  Future<void> _completeAssessment() async {
    if (_currentAssessment == null) return;

    _addBotMessage(
      '✅ All questions answered!\n\n'
      'Analyzing all your responses together...\n\n'
      'This may take a moment.',
    );
    _scrollToBottom();

    try {
      // Analyze ALL responses together and generate report
      final report = await MentalHealthService.analyzeAllResponses(_currentAssessment!);

      setState(() => _isLoading = false);

      _updateLastBotMessage(report);

      // Clear the assessment
      _currentAssessment = null;
    } catch (e) {
      setState(() => _isLoading = false);
      _addBotMessage(
        '❌ Failed to generate report. Please try again.\n\nError: ${e.toString()}',
      );
      _currentAssessment = null;
    }
  }

  Future<void> _captureFromFrontCamera() async {
    try {
      final XFile? image = await _picker.pickImage(
        source: ImageSource.camera,
        preferredCameraDevice: CameraDevice.front,
        maxWidth: 1200,
        maxHeight: 1200,
        imageQuality: 85,
      );

      if (image != null) {
        setState(() {
          _messages.add(ChatMessage.userImage(image.path));
        });
        _scrollToBottom();

        if (_currentDiseaseCheck != null) {
          await _processImage(image.path, _currentDiseaseCheck!);
          _currentDiseaseCheck = null;
        }
      }
    } catch (e) {
      _showSnackBar('Failed to capture image. Please try again.');
    }
  }

  Future<void> _processImage(String imagePath, DiseaseType diseaseType) async {
    setState(() => _isLoading = true);
    String? croppedImagePath;

    try {
      // Step 1: Segmentation
      _addBotMessage(
        '🔍 Processing image... Detecting ${diseaseType.bodyPart}...',
      );
      _scrollToBottom();

      final segmentationResult = await HealthService.sendToSegmentation(
        imagePath,
        diseaseType,
      );

      if (!segmentationResult.success) {
        setState(() => _isLoading = false);
        _addBotMessage(
          '❌ Could not detect ${diseaseType.bodyPart} clearly.\n\n'
          '${segmentationResult.error ?? 'Please try again with better lighting and positioning.'}\n\n'
          'Tips:\n• Ensure good lighting\n• Keep camera steady\n• ${diseaseType.positioningTip}',
        );
        return;
      }

      if (segmentationResult.confidence < BackendConfig.confidenceThreshold) {
        setState(() => _isLoading = false);
        _addBotMessage(
          '⚠️ Image quality is low (${segmentationResult.confidence.toStringAsFixed(1)}%).\n\n'
          'Please take another photo with:\n• Better lighting\n• ${diseaseType.positioningTip}\n• Steady camera',
        );
        return;
      }

      // Step 2: Crop image using bounding box from segmentation
      String imageForAnalysis = imagePath;
      bool isCropped = false;
      if (segmentationResult.hasBoundingBox) {
        final cropped = await HealthService.cropImageFromBbox(
          imagePath,
          segmentationResult.boundingBox!,
        );
        if (cropped != null) {
          croppedImagePath = cropped;
          imageForAnalysis = cropped;
          isCropped = true;
        }
      }

      // Step 3: Classification using cropped image
      _updateLastBotMessage(
        '✅ ${diseaseType.bodyPart} detected${isCropped ? ' and cropped' : ''}! Analyzing for ${diseaseType.displayName}...',
      );
      _scrollToBottom();

      final classificationResult = await HealthService.sendToClassification(
        imageForAnalysis,
        diseaseType,
      );

      setState(() => _isLoading = false);

      if (!classificationResult.success) {
        _addBotMessage(
          '❌ Analysis failed.\n\n${classificationResult.error ?? 'Please try again.'}',
        );
        // Cleanup cropped image
        if (croppedImagePath != null) {
          await HealthService.cleanupCroppedImage(croppedImagePath);
        }
        return;
      }

      // Display results using cropped image for VLM
      await _displayResults(
        classificationResult,
        diseaseType,
        imageForAnalysis,
        isCropped: isCropped,
      );

      // Cleanup cropped image after VLM analysis
      if (croppedImagePath != null) {
        await HealthService.cleanupCroppedImage(croppedImagePath);
      }
    } catch (e) {
      setState(() => _isLoading = false);
      _addBotMessage(
        '❌ Error processing image: ${e.toString()}\n\nPlease check your internet connection and try again.',
      );
      // Cleanup on error
      if (croppedImagePath != null) {
        await HealthService.cleanupCroppedImage(croppedImagePath);
      }
    }
  }

  Future<void> _displayResults(
    ClassificationResult result,
    DiseaseType diseaseType,
    String imagePath, {
    bool isCropped = false,
  }) async {
    final emoji = result.isHealthy ? '✅' : '⚠️';
    final riskLevel = result.isHealthy ? 'Low Risk' : 'Potential Risk Detected';

    String resultText =
        '$emoji ${diseaseType.displayName} Analysis Results\n\n';
    resultText += '📊 Prediction: ${result.className}\n';
    resultText += '📈 Confidence: ${result.confidence.toStringAsFixed(1)}%\n';
    resultText += '🎯 Status: $riskLevel\n';

    if (result.probabilities != null && result.probabilities!.isNotEmpty) {
      resultText += '\n📉 Details:\n';
      result.probabilities!.forEach((key, value) {
        final prob = (value as num).toDouble();
        resultText += '• $key: ${prob.toStringAsFixed(1)}%\n';
      });
    }

    resultText +=
        '\n⚠️ Important: This is a screening tool only. Please consult a doctor for proper diagnosis.';

    _addBotMessage(resultText);

    // Optionally get VLM analysis with model results using cropped image
    if (BackendConfig.useLLM) {
      setState(() => _isLoading = true);
      _addBotMessage('🤖 Getting AI insights${isCropped ? ' from cropped image' : ''}...');
      _scrollToBottom();

      try {
        final aiAnalysis = await AIService.analyzeImageWithContext(
          imagePath,
          diseaseType,
          classificationResult: result,
          isCroppedImage: isCropped,
        );
        
        _updateLastBotMessage('🤖 AI Insights:\n\n$aiAnalysis');
      } catch (e) {
        _updateLastBotMessage('🤖 AI insights unavailable at the moment.');
      }
      
      setState(() => _isLoading = false);
    }
  }

  void _addBotMessage(String text) {
    setState(() {
      _messages.add(ChatMessage.botText(text));
    });
    _scrollToBottom();
  }

  void _updateLastBotMessage(String text) {
    setState(() {
      for (int i = _messages.length - 1; i >= 0; i--) {
        if (_messages[i].isBot) {
          _messages[i] = ChatMessage.botText(text);
          break;
        }
      }
    });
  }

  void _showSnackBar(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(message), behavior: SnackBarBehavior.floating),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: AppTheme.backgroundColor,
      appBar: AppBar(
        backgroundColor: AppTheme.primaryColor,
        foregroundColor: Colors.white,
        elevation: 0,
        title: Row(
          children: [
            const CircleAvatar(
              radius: 18,
              backgroundColor: Colors.white24,
              child: Text('🏥', style: TextStyle(fontSize: 20)),
            ),
            const SizedBox(width: 12),
            Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Jilo Health',
                  style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                ),
                Text(
                  BackendConfig.useLLM ? 'AI Health Assistant' : 'Health Assistant',
                  style: const TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.normal,
                  ),
                ),
              ],
            ),
          ],
        ),
        actions: [
          // Reset chat button
          IconButton(
            icon: const Icon(Icons.refresh),
            tooltip: 'Reset Chat',
            onPressed: _showResetDialog,
          ),
          PopupMenuButton<String>(
            icon: const Icon(Icons.more_vert),
            onSelected: (value) {
              if (value == 'reset') {
                _showResetDialog();
              } else if (value == 'toggle_llm') {
                setState(() {
                  BackendConfig.useLLM = !BackendConfig.useLLM;
                });
                _showSnackBar(
                  BackendConfig.useLLM
                      ? '🤖 Switched to AI Mode (LLM)'
                      : '📋 Switched to Rule-based Mode',
                );
              }
            },
            itemBuilder: (context) => [
              PopupMenuItem(
                value: 'toggle_llm',
                child: Row(
                  children: [
                    Icon(
                      BackendConfig.useLLM ? Icons.psychology : Icons.rule,
                      color: AppTheme.primaryColor,
                    ),
                    const SizedBox(width: 8),
                    Text(
                      BackendConfig.useLLM
                          ? 'Switch to Rule-based'
                          : 'Switch to AI (LLM)',
                    ),
                  ],
                ),
              ),
              const PopupMenuDivider(),
              const PopupMenuItem(
                value: 'reset',
                child: Row(
                  children: [
                    Icon(Icons.refresh, color: Colors.black54),
                    SizedBox(width: 8),
                    Text('New Chat'),
                  ],
                ),
              ),
            ],
          ),
        ],
      ),
      body: Column(
        children: [
          // Listening indicator
          if (_isListening)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(vertical: 8),
              color: Colors.red.withOpacity(0.1),
              child: const Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Icon(Icons.mic, color: Colors.red, size: 20),
                  SizedBox(width: 8),
                  Text(
                    'Listening... Speak now',
                    style: TextStyle(
                      color: Colors.red,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ],
              ),
            ),
          Expanded(
            child: ListView.builder(
              controller: _scrollController,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 16),
              itemCount: _messages.length + (_isLoading ? 1 : 0),
              itemBuilder: (context, index) {
                if (index == _messages.length && _isLoading) {
                  return const TypingIndicator();
                }
                return MessageBubble(
                  message: _messages[index],
                  onCameraPressed: _captureFromFrontCamera,
                  onImageTapped: _captureFromFrontCamera,
                );
              },
            ),
          ),
          ChatInput(
            controller: _textController,
            onCameraPressed: _captureFromFrontCamera,
            onMicPressed: _toggleListening,
            onSubmitted: _handleSubmit,
            isListening: _isListening,
          ),
        ],
      ),
    );
  }

  @override
  void dispose() {
    _textController.dispose();
    _scrollController.dispose();
    _speech.stop();
    super.dispose();
  }
}
