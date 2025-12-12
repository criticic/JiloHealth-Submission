import 'disease_type.dart';

/// Types of messages in chat
enum MessageType { text, image }

/// Who sent the message
enum MessageSender { user, bot }

/// Represents a single chat message
class ChatMessage {
  final String? text;
  final String? imagePath;
  final MessageType type;
  final MessageSender sender;
  final DateTime timestamp;
  final DiseaseType? awaitingImageFor;

  ChatMessage({
    this.text,
    this.imagePath,
    required this.type,
    required this.sender,
    DateTime? timestamp,
    this.awaitingImageFor,
  }) : timestamp = timestamp ?? DateTime.now();

  /// Create a text message from user
  factory ChatMessage.userText(String text) {
    return ChatMessage(
      text: text,
      type: MessageType.text,
      sender: MessageSender.user,
    );
  }

  /// Create a text message from bot
  factory ChatMessage.botText(String text, {DiseaseType? awaitingImageFor}) {
    return ChatMessage(
      text: text,
      type: MessageType.text,
      sender: MessageSender.bot,
      awaitingImageFor: awaitingImageFor,
    );
  }

  /// Create an image message from user
  factory ChatMessage.userImage(String imagePath) {
    return ChatMessage(
      imagePath: imagePath,
      type: MessageType.image,
      sender: MessageSender.user,
    );
  }

  /// Check if this is a user message
  bool get isUser => sender == MessageSender.user;

  /// Check if this is a bot message
  bool get isBot => sender == MessageSender.bot;

  /// Check if this is a text message
  bool get isText => type == MessageType.text;

  /// Check if this is an image message
  bool get isImage => type == MessageType.image;
}
