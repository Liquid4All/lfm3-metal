import XCTest

// Taps Allow on the pending "Allow "Pipette" to find devices on local networks?" alert, and nothing else.
final class AllowLocalNetwork: XCTestCase {
  func testAllow() {
    let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
    let alert = springboard.alerts.matching(NSPredicate(format: "label CONTAINS[c] 'local network'")).firstMatch
    XCTAssertTrue(alert.waitForExistence(timeout: 15), "no local network alert:\n\(springboard.debugDescription)")
    print("alert: \(alert.label)")
    let allow = alert.buttons["Allow"]
    XCTAssertTrue(allow.exists, "no Allow button:\n\(alert.debugDescription)")
    allow.tap()
    XCTAssertTrue(alert.waitForNonExistence(timeout: 10), "the alert is still there")
  }
}
