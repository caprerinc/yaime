import Cocoa
import SwiftUI

@MainActor
final class CorrectionBadgeViewModel: ObservableObject {
    @Published var originalSurface: String = ""
    @Published var correctedSurface: String = ""
}

struct CorrectionBadgePillView: View {
    @ObservedObject var model: CorrectionBadgeViewModel

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(Color.orange)
                .frame(width: 6, height: 6)
            Text("自動補正: \(model.originalSurface) → \(model.correctedSurface)")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.primary)
                .lineLimit(1)
            Text("· Spaceで戻す")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(.ultraThinMaterial)
        .clipShape(Capsule())
        .overlay(
            Capsule()
                .strokeBorder(Color.primary.opacity(0.14), lineWidth: 0.8)
        )
    }
}

@MainActor
final class CorrectionBadgeController {
    static let shared = CorrectionBadgeController()

    private let model = CorrectionBadgeViewModel()
    private let panel: NSPanel
    private let hosting: NSHostingView<CorrectionBadgePillView>

    private init() {
        let rootView = CorrectionBadgePillView(model: model)
        self.hosting = NSHostingView(rootView: rootView)

        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 220, height: 28),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        p.isFloatingPanel = true
        p.level = .statusBar
        p.hasShadow = true
        p.isOpaque = false
        p.backgroundColor = .clear
        p.ignoresMouseEvents = true
        p.hidesOnDeactivate = false
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        p.contentView = hosting
        self.panel = p
    }

    func update(notice: CorrectionNoticeModel, cursorRect: NSRect) {
        model.originalSurface = notice.original_surface
        model.correctedSurface = notice.corrected_surface
        hosting.invalidateIntrinsicContentSize()
        let size = hosting.fittingSize
        let width = max(140, min(380, size.width))
        let height = max(24, size.height)

        let targetScreen = NSScreen.screens.first(where: { $0.frame.contains(cursorRect.origin) })
            ?? NSScreen.main
            ?? NSScreen.screens.first
        let visibleFrame = targetScreen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)

        var x = cursorRect.minX
        if x + width > visibleFrame.maxX - 8 {
            x = visibleFrame.maxX - width - 8
        }
        if x < visibleFrame.minX + 8 {
            x = visibleFrame.minX + 8
        }

        // Prefer slightly above cursor line so typing below isn't obscured; flip below if near top edge
        var y = cursorRect.maxY + 6
        if y + height > visibleFrame.maxY - 8 {
            y = cursorRect.minY - height - 6
        }
        if y < visibleFrame.minY + 8 {
            y = visibleFrame.minY + 8
        }

        panel.setFrame(NSRect(x: x, y: y, width: width, height: height), display: true)
        if !panel.isVisible {
            panel.orderFrontRegardless()
        }
    }

    func hide() {
        if panel.isVisible {
            panel.orderOut(nil)
        }
    }
}
