import 'package:flutter/material.dart';
import '../theme/app_theme.dart';

/// Chat input area with text field and action buttons
class ChatInput extends StatelessWidget {
  final TextEditingController controller;
  final VoidCallback onCameraPressed;
  final VoidCallback onMicPressed;
  final ValueChanged<String> onSubmitted;
  final bool isListening;

  const ChatInput({
    super.key,
    required this.controller,
    required this.onCameraPressed,
    required this.onMicPressed,
    required this.onSubmitted,
    this.isListening = false,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: EdgeInsets.only(
        left: 16,
        right: 16,
        top: 12,
        bottom: MediaQuery.of(context).padding.bottom + 12,
      ),
      decoration: BoxDecoration(
        color: Colors.white,
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(0.05),
            blurRadius: 10,
            offset: const Offset(0, -2),
          ),
        ],
      ),
      child: Row(
        children: [
          // Camera button
          Container(
            decoration: BoxDecoration(
              color: AppTheme.primaryColor.withOpacity(0.1),
              borderRadius: BorderRadius.circular(12),
            ),
            child: IconButton(
              icon: const Icon(Icons.camera_alt_rounded),
              color: AppTheme.primaryColor,
              iconSize: 26,
              onPressed: onCameraPressed,
            ),
          ),
          const SizedBox(width: 8),
          // Mic button
          Container(
            decoration: BoxDecoration(
              color: isListening
                  ? Colors.red.withOpacity(0.2)
                  : AppTheme.primaryColor.withOpacity(0.1),
              borderRadius: BorderRadius.circular(12),
            ),
            child: IconButton(
              icon: Icon(isListening ? Icons.mic : Icons.mic_none_rounded),
              color: isListening ? Colors.red : AppTheme.primaryColor,
              iconSize: 26,
              onPressed: onMicPressed,
            ),
          ),
          const SizedBox(width: 8),
          // Text input
          Expanded(
            child: Container(
              decoration: BoxDecoration(
                color: AppTheme.backgroundColor,
                borderRadius: BorderRadius.circular(24),
                border: isListening
                    ? Border.all(color: Colors.red.withOpacity(0.5), width: 2)
                    : null,
              ),
              child: TextField(
                controller: controller,
                textCapitalization: TextCapitalization.sentences,
                decoration: InputDecoration(
                  hintText: isListening
                      ? 'Listening...'
                      : 'Type diabetes, anemia, or jaundice...',
                  hintStyle: TextStyle(
                    color: isListening ? Colors.red : Colors.grey,
                  ),
                  border: InputBorder.none,
                  contentPadding: const EdgeInsets.symmetric(
                    horizontal: 20,
                    vertical: 14,
                  ),
                ),
                onSubmitted: onSubmitted,
              ),
            ),
          ),
          const SizedBox(width: 8),
          // Send button
          Container(
            decoration: BoxDecoration(
              color: AppTheme.primaryColor,
              borderRadius: BorderRadius.circular(12),
            ),
            child: IconButton(
              icon: const Icon(Icons.send_rounded),
              color: Colors.white,
              iconSize: 24,
              onPressed: () => onSubmitted(controller.text),
            ),
          ),
        ],
      ),
    );
  }
}
