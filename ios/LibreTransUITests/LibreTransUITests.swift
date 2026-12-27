import XCTest

final class LibreTransUITests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    @MainActor
    func testSetupFlowRadarTranscriptAndPlayPauseToggle() throws {
        let app = XCUIApplication()
        app.launchArguments = ["--uitest-reset-setup"]
        app.launch()

        let startButton = app.buttons["complete_setup_button"]
        XCTAssertTrue(startButton.waitForExistence(timeout: 8), "First-run setup CTA should appear")
        startButton.tap()

        let radar = app.otherElements["big_clock_radar"]
        XCTAssertTrue(radar.waitForExistence(timeout: 5), "BigClockRadarView should be visible after setup")

        let transcript = app.otherElements["live_transcript_stream"]
        let transcriptScroll = app.scrollViews["live_transcript_stream"]
        XCTAssertTrue(transcript.exists || transcriptScroll.exists, "Live transcript stream should exist")

        let statusBar = app.scrollViews["live_status_bar"]
        XCTAssertTrue(statusBar.exists || app.otherElements["live_status_bar"].exists, "Status bar should exist")

        let toggleBtn = app.buttons["toggle_listening_button"]
        XCTAssertTrue(toggleBtn.waitForExistence(timeout: 4), "Play/Pause button should exist")
        toggleBtn.tap()

        let settingsBtn = app.buttons["open_settings_button"]
        XCTAssertTrue(settingsBtn.exists)
        settingsBtn.tap()

        let doneBtn = app.buttons["Done"]
        XCTAssertTrue(doneBtn.waitForExistence(timeout: 4), "Settings sheet should open")
        doneBtn.tap()

        XCTAssertTrue(radar.waitForExistence(timeout: 4), "Returning from Settings should show radar")
    }
}
