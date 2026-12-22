import Cocoa
import SwiftUI

@MainActor
final class CandidateViewModel: ObservableObject {
    @Published var modeBadge: String = "あ 逐次"
    @Published var focusedClauseText: String = ""
    @Published var focusedClauseIndex: Int = 0
    @Published var clauseCount: Int = 0
    @Published var rawRomaji: String = ""
    @Published var candidates: [CandidateDisplayModel] = []
    @Published var selectedIndex: Int = 0
    @Published var page: Int = 0
    @Published var totalPages: Int = 0
    @Published var totalCandidates: Int = 0
    @Published var latencyUs: UInt64 = 0
    @Published var showDebugOverlay: Bool = false

    var onSelectCandidate: ((Int) -> Void)?
}

struct CandidatePopupView: View {
    @ObservedObject var model: CandidateViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(model.modeBadge)
                    .font(.system(size: 11, weight: .semibold, design: .rounded))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2)
                    .background(badgeColor.opacity(0.18))
                    .foregroundStyle(badgeColor)
                    .clipShape(Capsule())

                if !model.focusedClauseText.isEmpty {
                    HStack(spacing: 4) {
                        Text(model.focusedClauseText)
                            .font(.system(size: 11, weight: .medium))
                            .lineLimit(1)
                            .truncationMode(.middle)
                        if model.clauseCount > 1 {
                            Text("\(model.focusedClauseIndex + 1)/\(model.clauseCount)")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.08))
                    .foregroundStyle(.primary)
                    .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .frame(maxWidth: 180, alignment: .leading)
                }

                if model.showDebugOverlay {
                    Text(model.rawRomaji)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 12)

                if model.totalPages > 1 {
                    Text("\(model.page + 1)/\(model.totalPages)")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                if model.showDebugOverlay {
                    Text(formattedLatency)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.tertiary)
                }
            }
            .padding(.horizontal, 10)
            .padding(.top, 8)

            Divider()
                .opacity(0.5)

            VStack(alignment: .leading, spacing: 2) {
                ForEach(Array(model.candidates.enumerated()), id: \.offset) { idx, item in
                    let isSelected = idx == model.selectedIndex
                    Button {
                        model.onSelectCandidate?(idx)
                    } label: {
                        HStack(spacing: 8) {
                            Text("\(idx + 1)")
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(isSelected ? Color.white.opacity(0.9) : Color.secondary)
                                .frame(width: 14, alignment: .trailing)

                            Text(item.surface)
                                .font(.system(size: 14, weight: isSelected ? .semibold : .regular))
                                .foregroundStyle(isSelected ? Color.white : Color.primary)
                                .lineLimit(1)

                            Spacer(minLength: 8)

                            if !item.annotation.isEmpty {
                                Text(item.annotation)
                                    .font(.system(size: 11))
                                    .foregroundStyle(isSelected ? Color.white.opacity(0.85) : Color.secondary)
                                    .lineLimit(1)
                            }

                            if model.showDebugOverlay && !item.source.isEmpty {
                                Text(item.source)
                                    .font(.system(size: 10, weight: .medium))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1.5)
                                    .background(
                                        isSelected
                                            ? Color.white.opacity(0.22)
                                            : Color.primary.opacity(0.07)
                                    )
                                    .foregroundStyle(isSelected ? Color.white : Color.secondary)
                                    .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
                            }
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .contentShape(Rectangle())
                        .background(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .fill(isSelected ? Color.accentColor : Color.clear)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 6)

            HStack {
                Text("Space: 変換/英語継続   ←→: 文節   Shift+←→: 伸縮   F6/F10: かな/英数")
                    .font(.system(size: 10))
                    .foregroundStyle(.tertiary)
                Spacer()
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 7)
        }
        .frame(minWidth: 320, maxWidth: 460)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.12), lineWidth: 0.8)
        )
    }

    private var badgeColor: Color {
        if model.modeBadge.contains("補正") {
            return .orange
        } else if model.modeBadge.contains("A") {
            return .teal
        } else {
            return .accentColor
        }
    }

    private var formattedLatency: String {
        if model.latencyUs < 1000 {
            return "\(model.latencyUs)µs"
        } else {
            return String(format: "%.1fms", Double(model.latencyUs) / 1000.0)
        }
    }
}

final class FloatingCandidatePanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

@MainActor
final class CandidateWindowController {
    static let shared = CandidateWindowController()

    let viewModel = CandidateViewModel()
    private let panel: FloatingCandidatePanel
    private let hostingView: NSHostingView<CandidatePopupView>

    private init() {
        let popup = CandidatePopupView(model: viewModel)
        self.hostingView = NSHostingView(rootView: popup)

        self.panel = FloatingCandidatePanel(
            contentRect: NSRect(x: 0, y: 0, width: 360, height: 220),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = NSWindow.Level(rawValue: Int(NSWindow.Level.popUpMenu.rawValue) + 1)
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView = hostingView
    }

    func update(response: EngineResponseModel, cursorRect: NSRect, onClickSelect: @escaping (Int) -> Void) {
        guard response.show_panel, !response.candidates.isEmpty else {
            hide()
            return
        }

        viewModel.modeBadge = response.mode_badge
        let nsPreedit = response.preedit as NSString
        let totalLen = nsPreedit.length
        if let (idx, clause) = response.clauses.enumerated().first(where: { $0.element.focused }) {
            let start = max(0, min(clause.start_utf16, totalLen))
            let len = max(0, min(clause.len_utf16, totalLen - start))
            viewModel.focusedClauseText = len > 0 ? nsPreedit.substring(with: NSRange(location: start, length: len)) : ""
            viewModel.focusedClauseIndex = idx
            viewModel.clauseCount = response.clauses.count
        } else {
            viewModel.focusedClauseText = ""
            viewModel.focusedClauseIndex = 0
            viewModel.clauseCount = 0
        }
        viewModel.rawRomaji = response.raw_romaji
        viewModel.candidates = response.candidates
        viewModel.selectedIndex = response.selected_index
        viewModel.page = response.page
        viewModel.totalPages = response.total_pages
        viewModel.totalCandidates = response.total_candidates
        viewModel.latencyUs = response.latency_us
        viewModel.showDebugOverlay = YaimeSharedEngine.shared.getCachedConfig().show_debug_overlay
        viewModel.onSelectCandidate = onClickSelect

        hostingView.layoutSubtreeIfNeeded()
        let fittingSize = hostingView.fittingSize
        let width = max(320, min(460, fittingSize.width))
        let height = max(90, fittingSize.height)

        var originX = cursorRect.origin.x
        var originY = cursorRect.origin.y - height - 6

        if let screen = NSScreen.screens.first(where: { NSMouseInRect(cursorRect.origin, $0.frame, false) }) ?? NSScreen.main {
            let visible = screen.visibleFrame
            if originX + width > visible.maxX {
                originX = visible.maxX - width - 8
            }
            if originX < visible.minX {
                originX = visible.minX + 8
            }
            if originY < visible.minY {
                originY = cursorRect.maxY + 6
            }
        }

        panel.setFrame(NSRect(x: originX, y: originY, width: width, height: height), display: true)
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
