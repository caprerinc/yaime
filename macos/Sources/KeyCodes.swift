import Cocoa

enum MacKeyCode {
    static let leftCommand: UInt16 = 0x37
    static let rightCommand: UInt16 = 0x36
    static let jisEisu: UInt16 = 0x66
    static let jisKana: UInt16 = 0x68
}

/// Opt-in Command-tap language switcher guarded against Cmd+Click, Cmd+Shortcut,
/// and long Command holds (> 250 ms).
final class CommandTapDetector {
    private var pendingCommandKeyCode: UInt16?
    private var pressTimestamp: TimeInterval = 0
    private var sawOtherInteraction = false
    private var mouseMonitor: Any?

    init() {
        self.mouseMonitor = NSEvent.addGlobalMonitorForEvents(
            matching: [.leftMouseDown, .rightMouseDown, .otherMouseDown]
        ) { [weak self] _ in
            self?.recordOtherInteraction()
        }
    }

    deinit {
        if let monitor = mouseMonitor {
            NSEvent.removeMonitor(monitor)
        }
    }

    func recordOtherInteraction() {
        if pendingCommandKeyCode != nil {
            sawOtherInteraction = true
        }
    }

    func handleFlagsChanged(_ event: NSEvent) -> Bool? {
        let keyCode = event.keyCode
        guard keyCode == MacKeyCode.leftCommand || keyCode == MacKeyCode.rightCommand else {
            if pendingCommandKeyCode != nil {
                sawOtherInteraction = true
            }
            return nil
        }

        let cmdPressed = event.modifierFlags.contains(.command)
        if cmdPressed {
            if NSEvent.pressedMouseButtons != 0 {
                pendingCommandKeyCode = nil
                sawOtherInteraction = true
                return nil
            }
            pendingCommandKeyCode = keyCode
            pressTimestamp = event.timestamp
            sawOtherInteraction = false
            return nil
        } else {
            defer {
                pendingCommandKeyCode = nil
                sawOtherInteraction = false
            }
            guard !sawOtherInteraction,
                  NSEvent.pressedMouseButtons == 0,
                  let pending = pendingCommandKeyCode,
                  pending == keyCode,
                  (event.timestamp - pressTimestamp) < 0.25 else {
                return nil
            }
            return keyCode == MacKeyCode.leftCommand
        }
    }
}
