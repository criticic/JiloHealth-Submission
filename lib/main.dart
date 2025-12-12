import 'package:flutter/material.dart';
import 'screens/chat_screen.dart';
import 'theme/app_theme.dart';

void main() {
  runApp(const JiloApp());
}

class JiloApp extends StatelessWidget {
  const JiloApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Jilo Health',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.themeData,
      home: const ChatScreen(),
    );
  }
}
