import 'dart:io';
import 'package:flutter/material.dart';
import 'package:gpt_markdown/gpt_markdown.dart';
import '../models/chat_message.dart';
import '../theme/app_theme.dart';

/// Chat message bubble widget
class MessageBubble extends StatelessWidget {
  final ChatMessage message;
  final VoidCallback? onCameraPressed;
  final VoidCallback? onImageTapped;

  const MessageBubble({
    super.key,
    required this.message,
    this.onCameraPressed,
    this.onImageTapped,
  });

  @override
  Widget build(BuildContext context) {
    final isUser = message.isUser;

    return Align(
      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: Container(
        margin: EdgeInsets.only(
          bottom: 16,
          left: isUser ? 80 : 0,
          right: isUser ? 0 : 80,
        ),
        child: Column(
          crossAxisAlignment: isUser
              ? CrossAxisAlignment.end
              : CrossAxisAlignment.start,
          children: [
            if (message.isImage && message.imagePath != null)
              _buildImageBubble()
            else if (message.isText && message.text != null)
              _buildTextBubble(context, isUser),
            if (message.awaitingImageFor != null && !isUser) ...[
              const SizedBox(height: 12),
              _buildCameraButton(),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildImageBubble() {
    return GestureDetector(
      onTap: onImageTapped,
      child: Container(
        constraints: const BoxConstraints(maxWidth: 250, maxHeight: 300),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(20),
          boxShadow: [
            BoxShadow(
              color: Colors.black.withOpacity(0.1),
              blurRadius: 10,
              offset: const Offset(0, 4),
            ),
          ],
        ),
        child: ClipRRect(
          borderRadius: BorderRadius.circular(20),
          child: Image.file(File(message.imagePath!), fit: BoxFit.cover),
        ),
      ),
    );
  }

  Widget _buildTextBubble(BuildContext context, bool isUser) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 14),
      decoration: BoxDecoration(
        color: isUser ? AppTheme.userBubbleColor : AppTheme.botBubbleColor,
        borderRadius: BorderRadius.only(
          topLeft: const Radius.circular(20),
          topRight: const Radius.circular(20),
          bottomLeft: Radius.circular(isUser ? 20 : 6),
          bottomRight: Radius.circular(isUser ? 6 : 20),
        ),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withOpacity(0.05),
            blurRadius: 10,
            offset: const Offset(0, 2),
          ),
        ],
      ),
      child: isUser
          ? Text(
              message.text!,
              style: TextStyle(
                color: AppTheme.userTextColor,
                fontSize: 16,
                height: 1.4,
              ),
            )
          : GptMarkdown(
              message.text!,
              style: TextStyle(
                color: AppTheme.botTextColor,
                fontSize: 16,
                height: 1.4,
              ),
            ),
    );
  }

  Widget _buildCameraButton() {
    return ElevatedButton.icon(
      onPressed: onCameraPressed,
      icon: const Icon(Icons.camera_alt, size: 20),
      label: const Text('Open Camera'),
      style: ElevatedButton.styleFrom(
        backgroundColor: AppTheme.primaryColor,
        foregroundColor: Colors.white,
        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
      ),
    );
  }
}
