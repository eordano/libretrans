import Foundation

public protocol HeadTrackingControlling: AnyObject {
    var onHeadingChanged: ((Float) -> Void)? { get set }
    var isHeadphoneMotionActive: Bool { get }
    func updateActiveState(foreground: Bool, listening: Bool, enabled: Bool)
    func recenterTwelveOClock()
    func stop()
}

#if os(iOS)
import CoreMotion

public final class HeadTrackingManager: HeadTrackingControlling, @unchecked Sendable {
    public var onHeadingChanged: ((Float) -> Void)?

    private let lock = NSLock()
    private let headphoneManager = CMHeadphoneMotionManager()
    private let deviceManager = CMMotionManager()
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "com.libretrans.ios.headtracking"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInteractive
        return q
    }()

    private var active: Bool = false
    private var usingHeadphones: Bool = false
    private var rawYawDeg: Float = 0
    private var zeroOffsetDeg: Float = 0

    public var isHeadphoneMotionActive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return active && usingHeadphones
    }

    public init() {}

    deinit {
        stop()
    }

    public func updateActiveState(foreground: Bool, listening: Bool, enabled: Bool) {
        let shouldRun = foreground && listening && enabled
        if shouldRun {
            startIfNeeded()
        } else {
            stop()
        }
    }

    public func recenterTwelveOClock() {
        lock.lock()
        zeroOffsetDeg = rawYawDeg
        lock.unlock()
        onHeadingChanged?(0)
    }

    public func stop() {
        lock.lock()
        let wasActive = active
        active = false
        usingHeadphones = false
        lock.unlock()
        guard wasActive else { return }
        if headphoneManager.isDeviceMotionActive {
            headphoneManager.stopDeviceMotionUpdates()
        }
        if deviceManager.isDeviceMotionActive {
            deviceManager.stopDeviceMotionUpdates()
        }
    }

    private func startIfNeeded() {
        lock.lock()
        if active {
            lock.unlock()
            return
        }
        active = true
        lock.unlock()

        if headphoneManager.isDeviceMotionAvailable {
            lock.lock()
            usingHeadphones = true
            lock.unlock()
            headphoneManager.startDeviceMotionUpdates(to: motionQueue) { [weak self] motion, _ in
                guard let self, let motion else { return }
                let yawDeg = Float(-motion.attitude.yaw * 180.0 / .pi)
                self.handleRawYaw(yawDeg)
            }
            return
        }

        if deviceManager.isDeviceMotionAvailable {
            lock.lock()
            usingHeadphones = false
            lock.unlock()
            deviceManager.deviceMotionUpdateInterval = 0.10
            deviceManager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: motionQueue) { [weak self] motion, _ in
                guard let self, let motion else { return }
                let yawDeg = Float(-motion.attitude.yaw * 180.0 / .pi)
                self.handleRawYaw(yawDeg)
            }
        } else {
            lock.lock()
            active = false
            usingHeadphones = false
            lock.unlock()
        }
    }

    private func handleRawYaw(_ yawDeg: Float) {
        guard yawDeg.isFinite else { return }
        lock.lock()
        guard active else {
            lock.unlock()
            return
        }
        rawYawDeg = yawDeg
        let relative = ClockDirection.normalizeAngleDeg(yawDeg - zeroOffsetDeg)
        lock.unlock()
        onHeadingChanged?(relative)
    }
}
#else
public final class HeadTrackingManager: HeadTrackingControlling, @unchecked Sendable {
    public var onHeadingChanged: ((Float) -> Void)?
    public var isHeadphoneMotionActive: Bool { false }

    public init() {}
    public func updateActiveState(foreground: Bool, listening: Bool, enabled: Bool) {
        _ = (foreground, listening, enabled)
    }
    public func recenterTwelveOClock() {
        onHeadingChanged?(0)
    }
    public func stop() {}
}
#endif
