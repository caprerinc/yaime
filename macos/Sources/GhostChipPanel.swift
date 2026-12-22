import Cocoa
import SwiftUI

@MainActor
final class GhostChipViewModel: ObservableObject {
    @Published var surface: String = ""
    @Published var armed: Bool = false
}

struct GhostChipView: View {
    @ObservedObject var model: GhostChipViewModel

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(Color(red: 0.17, green: 0.29, blue: 0.80))
                .opacity(model.armed ? 0.92 : 0.45)
                .frame(width: 6, height: 6)
            Text(model.surface)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Color.primary.opacity(model.armed ? 0.94 : 0.72))
                .lineLimit(1)
            Text("→ で確定")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(Color.primary.opacity(model.armed ? 0.78 : 0.45))
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background(Color.primary.opacity(model.armed ? 0.10 : 0.05))
                .clipShape(RoundedRectangle(cornerRadius: 4))
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(.ultraThinMaterial)
        .clipShape(Capsule())
        .overlay(
            Capsule()
                .strokeBorder(Color.primary.opacity(model.armed ? 0.20 : 0.12), lineWidth: 0.8)
        )
    }
}

@MainActor
final class GhostChipController {
    static let shared = GhostChipController()

    private let model = GhostChipViewModel()
    private let panel: NSPanel
    private let hosting: NSHostingView<GhostChipView>
    private var currentOwner: UUID?

    private init() {
        let rootView = GhostChipView(model: model)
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
        p.sharingType = .none
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        p.contentView = hosting
        self.panel = p
    }

    @discardableResult
    func update(ghost: GhostSuggestionModel, cursorRect: NSRect, armed: Bool, owner: UUID) -> Bool {
        guard cursorRect != .zero,
              cursorRect.height >= 4,
              cursorRect.height <= 200,
              cursorRect.origin.x.isFinite,
              cursorRect.origin.y.isFinite,
              cursorRect.width.isFinite,
              cursorRect.height.isFinite,
              let targetScreen = NSScreen.screens.first(where: {
                  $0.visibleFrame.insetBy(dx: -80, dy: -80).contains(cursorRect.origin)
              })
        else {
            hide(ifOwner: owner)
            return false
        }

        currentOwner = owner
        model.surface = ghost.surface
        model.armed = armed
        hosting.invalidateIntrinsicContentSize()
        let size = hosting.fittingSize
        let width = max(120, min(380, size.width))
        let height = max(24, size.height)

        let visibleFrame = targetScreen.visibleFrame
        var x = cursorRect.minX
        if x + width > visibleFrame.maxX - 8 {
            x = visibleFrame.maxX - width - 8
        }
        if x < visibleFrame.minX + 8 {
            x = visibleFrame.minX + 8
        }

        // Default below marked text so CorrectionBadgePanel (above) never collides.
        var y = cursorRect.minY - height - 6
        if y < visibleFrame.minY + 8 {
            y = cursorRect.maxY + 6
        }
        if y + height > visibleFrame.maxY - 8 {
            y = visibleFrame.maxY - height - 8
        }
        if y < visibleFrame.minY + 8 {
            y = visibleFrame.minY + 8
        }

        panel.setFrame(NSRect(x: x, y: y, width: width, height: height), display: true)
        if !panel.isVisible {
            panel.orderFrontRegardless()
        }
        return true
    }

    func setArmed(_ armed: Bool) {
        if panel.isVisible {
            model.armed = armed
        }
    }

    func hide(ifOwner owner: UUID?) {
        if owner == nil || currentOwner == owner {
            if panel.isVisible {
                panel.orderOut(nil)
            }
            currentOwner = nil
        }
    }

    func hide() {
        hide(ifOwner: nil)
    }
}
