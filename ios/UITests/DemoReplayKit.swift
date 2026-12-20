import XCTest

// Runs `demo` and taps iOS's screen capture consent (Record Screen) whenever one is up, until the app ends:
// a prompt left by an earlier, stopped run can come before the run's own.
final class DemoReplayKit: XCTestCase {
  func testDemo() {
    let app = XCUIApplication()
    app.launchArguments = ["demo", "--max-wait", "1800"]
    app.launch()
    let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
    let consent = springboard.buttons.matching(NSPredicate(format: "label ==[c] 'Record Screen'")).firstMatch
    let deadline = Date().addingTimeInterval(2400)
    var taps = 0
    while Date() < deadline, !app.wait(for: .notRunning, timeout: 1) {
      if consent.exists {
        consent.tap()
        taps += 1
        print("consent: tapped Record Screen (\(taps))")
      } else if springboard.alerts.count > 0 {
        XCTFail("an alert without Record Screen:\n\(springboard.alerts.firstMatch.debugDescription)")
        return
      }
    }
    XCTAssertGreaterThan(taps, 0, "no consent prompt")
    XCTAssertEqual(app.state, .notRunning, "the demo did not end within 2400 s")
  }
}
