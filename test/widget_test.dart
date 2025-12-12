import 'package:flutter_test/flutter_test.dart';
import 'package:jilo/main.dart';

void main() {
  testWidgets('App renders chat screen', (WidgetTester tester) async {
    await tester.pumpWidget(const JiloApp());

    // Verify that the app title is shown
    expect(find.text('Jilo Health'), findsOneWidget);

    // Verify the welcome message is shown
    expect(find.textContaining('नमस्ते'), findsOneWidget);
  });
}
