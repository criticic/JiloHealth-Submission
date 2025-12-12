import 'package:flutter/material.dart';

/// App theme configuration
class AppTheme {
  // Brand colors
  static const Color primaryColor = Color(0xFF2E7D32);
  static const Color backgroundColor = Color(0xFFF5F7F5);
  static const Color surfaceColor = Colors.white;

  // Message bubble colors
  static const Color userBubbleColor = primaryColor;
  static const Color botBubbleColor = surfaceColor;
  static Color userTextColor = Colors.white;
  static Color botTextColor = Colors.grey[800]!;

  /// Get the app theme data
  static ThemeData get themeData {
    return ThemeData(
      colorScheme: ColorScheme.fromSeed(
        seedColor: primaryColor,
        brightness: Brightness.light,
      ),
      fontFamily: 'Roboto',
      useMaterial3: true,
    );
  }
}
