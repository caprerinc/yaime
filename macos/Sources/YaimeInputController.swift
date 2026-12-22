import ApplicationServices
import Carbon.HIToolbox
import Cocoa
import InputMethodKit

@objc(YaimeInputController)
final class YaimeInputController: IMKInputController {
    private struct CachedAXContext {
        let timestamp: CFAbsoluteTime
        let bundleId: String?
        let left: String?
        let right: String?
    }

    private static let axCacheTTL: CFTimeInterval = 0.25
    private static let attrFailBackoffSeconds: CFTimeInterval = 30.0
    private static let attrFailThreshold = 3
    private static let maxAXFallbackChars = 50_000
    private static let idleRerankDelaySeconds: TimeInterval = 0.18
    private static let ghostShowDelaySeconds: TimeInterval = 0.15
    private static let ghostArmDelaySeconds: TimeInterval = 0.12
    private static let ghostAutoHideSeconds: TimeInterval = 10.0
    private static let rerankQueue = DispatchQueue(label: "dev.yaime.rerank", qos: .userInitiated)
    private static var ghostPausedForSession = false

    private let session = YaimeSessionClient()
    private let cmdTapDetector = CommandTapDetector()
    private var axContextCache: CachedAXContext?
    private var attrFailState: [String: (count: Int, blockedUntil: CFAbsoluteTime)] = [:]
    private var idleRerankTimer: Timer?
    private var idleRerankGeneration: UInt64 = 0
    private weak var idleRerankClientObj: AnyObject?
    private var ghostTimer: Timer?
    private var ghostGeneration: UInt64 = 0
    private var pendingGhostId: UInt32?
    private var displayedGhostId: UInt32?
    private var displayedGhostSince: CFAbsoluteTime?
    private var displayedGhostArmed = false
    private var lastGhostModel: GhostSuggestionModel?
    private var lastGhostRect: NSRect = .zero
    private let ghostOwnerToken = UUID()
    private var lastCountedShownGhostId: UInt32?

    deinit {
        idleRerankTimer?.invalidate()
        ghostTimer?.invalidate()
        let owner = ghostOwnerToken
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                GhostChipController.shared.hide(ifOwner: owner)
            }
        }
    }

    override func activateServer(_ sender: Any!) {
        cancelIdleRerankTimer()
        lastCountedShownGhostId = nil
        cancelGhostTimersAndHide(dismissInSession: true)
        axContextCache = nil
        super.activateServer(sender)
    }

    override func deactivateServer(_ sender: Any!) {
        cancelIdleRerankTimer()
        lastCountedShownGhostId = nil
        cancelGhostTimersAndHide(dismissInSession: true)
        commitPendingPreedit(to: sender, fetchContext: false)
        session.resetContext()
        axContextCache = nil
        updateAuxiliaryPanelsSync(response: .unhandled, cursorRect: .zero, hasValidCursorRect: false, client: nil)
        super.deactivateServer(sender)
    }

    override func commitComposition(_ sender: Any!) {
        cancelIdleRerankTimer()
        lastCountedShownGhostId = nil
        cancelGhostTimersAndHide(dismissInSession: true)
        commitPendingPreedit(to: sender, fetchContext: false)
        session.resetContext()
        axContextCache = nil
        updateAuxiliaryPanelsSync(response: .unhandled, cursorRect: .zero, hasValidCursorRect: false, client: nil)
    }

    override func setValue(_ value: Any!, forTag tag: Int, client sender: Any!) {
        if let modeId = value as? String {
            cancelIdleRerankTimer()
            lastCountedShownGhostId = nil
            cancelGhostTimersAndHide(dismissInSession: true)
            if modeId == "dev.yaime.inputmethod.YAIME.Roman" {
                let resp = session.setDirectEnglish(true)
                if !resp.committed.isEmpty || !resp.preedit.isEmpty {
                    applyEngineResponse(resp, client: sender)
                }
            } else if modeId == "dev.yaime.inputmethod.YAIME.Japanese" {
                let resp = session.setDirectEnglish(false)
                if !resp.committed.isEmpty || !resp.preedit.isEmpty {
                    applyEngineResponse(resp, client: sender)
                }
            }
        }
        super.setValue(value, forTag: tag, client: sender)
    }

    override func recognizedEvents(_ sender: Any!) -> Int {
        let mask: NSEvent.EventTypeMask = [.keyDown, .flagsChanged]
        return Int(mask.rawValue)
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event else { return false }
        if IsSecureEventInputEnabled() {
            cancelIdleRerankTimer()
            lastCountedShownGhostId = nil
            cancelGhostTimersAndHide(dismissInSession: true)
            if session.hasPreedit() {
                session.resetContext()
                if let client = sender as? IMKTextInput {
                    let bid = client.bundleIdentifier()
                    if yaime_safe_imk_marked_range(client as AnyObject, bid).location != NSNotFound {
                        _ = yaime_safe_imk_set_marked_text(
                            client as AnyObject,
                            bid,
                            "" as NSString,
                            NSRange(location: 0, length: 0),
                            NSRange(location: NSNotFound, length: NSNotFound)
                        )
                    }
                }
                axContextCache = nil
                updateAuxiliaryPanelsSync(response: .unhandled, cursorRect: .zero, hasValidCursorRect: false, client: nil)
            }
            return false
        }

        let config = YaimeSharedEngine.shared.getCachedConfig()
        let client = sender as? IMKTextInput
        let bundleId = client?.bundleIdentifier()

        if let bid = bundleId, config.excluded_bundle_ids.contains(bid) {
            cancelGhostTimersAndHide(dismissInSession: true)
            return false
        }
        let isCodeSafe = bundleId.map { config.code_safe_bundle_ids.contains($0) } ?? false
        session.setCodeSafe(isCodeSafe)
        let autosuggestAllowed = !Self.ghostPausedForSession && !isCodeSafe && !config.isAutosuggestDenied(bundleId: bundleId)
        session.setAutosuggestAllowed(autosuggestAllowed)
        if !autosuggestAllowed {
            cancelGhostTimersAndHide(dismissInSession: false)
        }

        if event.type == .flagsChanged {
            guard config.cmd_tap_switch else { return false }
            if let switchDirectEnglish = cmdTapDetector.handleFlagsChanged(event) {
                cancelIdleRerankTimer()
                cancelGhostTimersAndHide(dismissInSession: true)
                let resp = session.setDirectEnglish(switchDirectEnglish)
                AnalyticsManager.shared.capture("mode_toggled", properties: [
                    "direct_english": switchDirectEnglish,
                ])
                applyEngineResponse(resp, client: sender)
            }
            return false
        }

        guard event.type == .keyDown else { return false }
        cmdTapDetector.recordOtherInteraction()

        if event.modifierFlags.contains(.command) {
            cancelIdleRerankTimer()
            cancelGhostTimersAndHide(dismissInSession: true)
            if session.hasPreedit() {
                commitPendingPreedit(to: sender, fetchContext: false)
                session.resetContext()
                updateAuxiliaryPanelsSync(response: .unhandled, cursorRect: .zero, hasValidCursorRect: false, client: nil)
            }
            return false
        }

        cancelIdleRerankTimer()

        let chars = event.characters ?? ""
        guard session.willConsumeKey(keyCode: event.keyCode, characters: chars, modifiers: event.modifierFlags) else {
            if session.hasPreedit() && event.modifierFlags.contains(.control) {
                cancelIdleRerankTimer()
                cancelGhostTimersAndHide(dismissInSession: true)
                commitPendingPreedit(to: sender, fetchContext: false)
                session.resetContext()
                updateAuxiliaryPanelsSync(response: .unhandled, cursorRect: .zero, hasValidCursorRect: false, client: nil)
            }
            return false
        }

        // Only accept ghost on non-repeat accept key (Right Arrow or Ctrl+F).
        let isGhostAcceptKey = event.keyCode == UInt16(kVK_RightArrow)
            || (event.modifierFlags.contains(.control) && event.keyCode == UInt16(kVK_ANSI_F))
        if event.isARepeat && isGhostAcceptKey {
            cancelGhostTimersAndHide(dismissInSession: true)
        }

        let (leftCtx, rightCtx) = extractSurroundingContext(from: client, config: config)
        let resp = session.processKey(
            keyCode: event.keyCode,
            characters: chars,
            modifiers: event.modifierFlags,
            leftContext: leftCtx,
            rightContext: rightCtx
        )
        if resp.handled {
            applyEngineResponse(resp, client: sender)
            if !resp.preedit.isEmpty && !resp.show_panel {
                scheduleIdleRerankTimer(client: sender)
            } else {
                cancelIdleRerankTimer()
            }
        }
        return resp.handled
    }

    override func menu() -> NSMenu! {
        let menu = NSMenu(title: "YAIME")

        let settingsItem = NSMenuItem(
            title: "YAIME の設定…",
            action: #selector(openSettings(_:)),
            keyEquivalent: ","
        )
        settingsItem.target = self
        menu.addItem(settingsItem)

        let dictItem = NSMenuItem(
            title: "ユーザー辞書フォルダを開く",
            action: #selector(openDataDirectory(_:)),
            keyEquivalent: ""
        )
        dictItem.target = self
        menu.addItem(dictItem)

        let reloadItem = NSMenuItem(
            title: "ユーザー辞書を再読み込み",
            action: #selector(reloadUserDict(_:)),
            keyEquivalent: ""
        )
        reloadItem.target = self
        menu.addItem(reloadItem)

        let updateItem = NSMenuItem(
            title: "辞書アップデートを確認",
            action: #selector(checkDictUpdates(_:)),
            keyEquivalent: ""
        )
        updateItem.target = self
        menu.addItem(updateItem)

        let appUpdateItem = NSMenuItem(
            title: "アプリのアップデートを確認",
            action: #selector(checkAppUpdates(_:)),
            keyEquivalent: ""
        )
        appUpdateItem.target = self
        menu.addItem(appUpdateItem)

        if YaimeSharedEngine.shared.getCachedConfig().autosuggest_enabled {
            let ghostPauseItem = NSMenuItem(
                title: "予測ゴーストを一時停止（記録も停止）",
                action: #selector(toggleGhostPaused(_:)),
                keyEquivalent: ""
            )
            ghostPauseItem.target = self
            ghostPauseItem.state = Self.ghostPausedForSession ? .on : .off
            menu.addItem(ghostPauseItem)
        }

        return menu
    }

    @objc private func openSettings(_ sender: Any?) {
        if Thread.isMainThread {
            MainActor.assumeIsolated {
                SettingsWindowController.shared.show()
            }
        } else {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    SettingsWindowController.shared.show()
                }
            }
        }
    }

    @objc private func openDataDirectory(_ sender: Any?) {
        NSWorkspace.shared.open(YaimeSharedEngine.shared.dataDirectory)
    }

    @objc private func reloadUserDict(_ sender: Any?) {
        YaimeSharedEngine.shared.reloadUserDict()
        AnalyticsManager.shared.capture("user_dict_reloaded")
    }

    @objc private func checkDictUpdates(_ sender: Any?) {
        DictionaryUpdater.shared.checkForUpdates(force: true)
    }

    @objc private func checkAppUpdates(_ sender: Any?) {
        AppUpdater.shared.checkForUpdates(force: true)
    }

    @objc private func toggleGhostPaused(_ sender: Any?) {
        Self.ghostPausedForSession.toggle()
        session.setAutosuggestAllowed(!Self.ghostPausedForSession)
        if Self.ghostPausedForSession {
            cancelGhostTimersAndHide(dismissInSession: true)
        }
    }

    private func extractSurroundingContext(
        from client: IMKTextInput?,
        config: EngineConfigModel = YaimeSharedEngine.shared.getCachedConfig()
    ) -> (String?, String?) {
        guard !IsSecureEventInputEnabled(), let client = client else { return (nil, nil) }

        let bundleId = client.bundleIdentifier()
        let now = CFAbsoluteTimeGetCurrent()
        let attrBlocked = bundleId.flatMap { attrFailState[$0] }.map { now < $0.blockedUntil } ?? false

        var leftCtx: String? = nil
        var rightCtx: String? = nil
        var anchorStart = NSNotFound

        if !attrBlocked {
            let marked = yaime_safe_imk_marked_range(client as AnyObject, bundleId)
            let selected = yaime_safe_imk_selected_range(client as AnyObject, bundleId)
            let anchorEnd: Int

            if marked.location != NSNotFound {
                anchorStart = marked.location
                anchorEnd = marked.location + marked.length
            } else if selected.location != NSNotFound {
                anchorStart = selected.location
                anchorEnd = selected.location + selected.length
            } else {
                anchorStart = NSNotFound
                anchorEnd = NSNotFound
            }

            if anchorStart != NSNotFound {
                if anchorStart == 0 {
                    leftCtx = ""
                } else {
                    let leftWindows = config.use_full_field_context ? [512, 64] : [16]
                    for winLen in leftWindows {
                        let start = max(0, anchorStart - winLen)
                        let len = anchorStart - start
                        if len > 0, let attr = yaime_safe_imk_attributed_substring(client as AnyObject, bundleId, NSRange(location: start, length: len), false) {
                            leftCtx = attr.string
                            break
                        }
                    }
                }

                let rightWindows = config.use_full_field_context ? [64] : [16]
                for winLen in rightWindows {
                    if let attrRight = yaime_safe_imk_attributed_substring(client as AnyObject, bundleId, NSRange(location: anchorEnd, length: winLen), true) {
                        rightCtx = attrRight.string
                        break
                    }
                }
            }

            if let bid = bundleId {
                if anchorStart > 0 && leftCtx == nil {
                    let nextCount = (attrFailState[bid]?.count ?? 0) + 1
                    let blockedUntil = nextCount >= Self.attrFailThreshold ? now + Self.attrFailBackoffSeconds : 0
                    attrFailState[bid] = (count: nextCount, blockedUntil: blockedUntil)
                } else if leftCtx != nil {
                    attrFailState[bid] = nil
                }
            }
        }

        let needAXFallback = leftCtx == nil || ((leftCtx?.count ?? 0) < 16 && (anchorStart == NSNotFound || anchorStart > 16))
        if config.use_full_field_context
            && config.use_accessibility_context
            && needAXFallback
            && AXIsProcessTrusted()
        {
            let (axLeft, axRight) = extractAccessibilityContext(bundleId: bundleId)
            if let axLeft = axLeft, (leftCtx == nil || axLeft.count > (leftCtx?.count ?? 0)) {
                leftCtx = axLeft
            }
            if rightCtx == nil, let axRight = axRight {
                rightCtx = axRight
            }
        }

        return (leftCtx, rightCtx)
    }

    private func extractAccessibilityContext(bundleId: String?) -> (String?, String?) {
        guard !IsSecureEventInputEnabled() else { return (nil, nil) }

        let now = CFAbsoluteTimeGetCurrent()
        if let cached = axContextCache,
           cached.bundleId == bundleId,
           (now - cached.timestamp) <= Self.axCacheTTL
        {
            return (cached.left, cached.right)
        }

        let systemWide = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(systemWide, 0.05)

        var focusedRef: CFTypeRef?
        let focusErr = AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &focusedRef)
        guard focusErr == .success, let focusedObj = focusedRef, CFGetTypeID(focusedObj) == AXUIElementGetTypeID() else {
            axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: nil, right: nil)
            return (nil, nil)
        }
        let element = focusedObj as! AXUIElement
        AXUIElementSetMessagingTimeout(element, 0.05)

        // Never inspect password / secure text fields
        var subroleRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXSubroleAttribute as CFString, &subroleRef) == .success,
           let subrole = subroleRef as? String,
           subrole == (kAXSecureTextFieldSubrole as String)
        {
            axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: nil, right: nil)
            return (nil, nil)
        }

        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
              let rangeObj = rangeRef,
              CFGetTypeID(rangeObj) == AXValueGetTypeID()
        else {
            axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: nil, right: nil)
            return (nil, nil)
        }

        var cfRange = CFRange(location: 0, length: 0)
        guard AXValueGetValue(rangeObj as! AXValue, .cfRange, &cfRange),
              cfRange.location != kCFNotFound,
              cfRange.location >= 0
        else {
            axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: nil, right: nil)
            return (nil, nil)
        }

        var countRef: CFTypeRef?
        let charCount: Int? = (AXUIElementCopyAttributeValue(element, kAXNumberOfCharactersAttribute as CFString, &countRef) == .success)
            ? (countRef as? NSNumber)?.intValue
            : nil

        let rawLoc = Int(cfRange.location)
        let rawSelEnd = Int(cfRange.location + max(0, cfRange.length))
        let loc = charCount.map { min(rawLoc, max(0, $0)) } ?? rawLoc
        let selEnd = charCount.map { min(rawSelEnd, max(0, $0)) } ?? rawSelEnd

        // Prefer range-bounded parameterized reads over copying full megabyte kAXValue buffers.
        let leftStart = max(0, loc - 512)
        let leftLen = loc - leftStart
        var leftParameterized: String? = (leftLen == 0) ? "" : nil
        if leftLen > 0 {
            var qLeft = CFRange(location: leftStart, length: leftLen)
            if let qVal = AXValueCreate(.cfRange, &qLeft) {
                var strRef: CFTypeRef?
                if AXUIElementCopyParameterizedAttributeValue(
                    element,
                    kAXStringForRangeParameterizedAttribute as CFString,
                    qVal,
                    &strRef
                ) == .success, let s = strRef as? String {
                    leftParameterized = s
                }
            }
        }

        if let leftStr = leftParameterized {
            let maxRight = charCount.map { max(0, $0 - selEnd) } ?? 64
            let rightLen = min(64, maxRight)
            var rightStr = ""
            if rightLen > 0 {
                var qRight = CFRange(location: selEnd, length: rightLen)
                if let qVal = AXValueCreate(.cfRange, &qRight) {
                    var strRef: CFTypeRef?
                    if AXUIElementCopyParameterizedAttributeValue(
                        element,
                        kAXStringForRangeParameterizedAttribute as CFString,
                        qVal,
                        &strRef
                    ) == .success, let s = strRef as? String {
                        rightStr = s
                    }
                }
            }
            axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: leftStr, right: rightStr)
            return (leftStr, rightStr)
        }

        if let charCount = charCount, charCount > Self.maxAXFallbackChars {
            axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: nil, right: nil)
            return (nil, nil)
        }

        var valueRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let fullText = valueRef as? String,
              !fullText.isEmpty
        else {
            axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: nil, right: nil)
            return (nil, nil)
        }

        let nsText = fullText as NSString
        let totalLen = nsText.length
        let clampedLoc = min(loc, totalLen)
        let clampedEnd = min(selEnd, totalLen)

        let fbLeftStart = max(0, clampedLoc - 512)
        let fbLeftLen = clampedLoc - fbLeftStart
        let leftStr = fbLeftLen > 0 ? nsText.substring(with: NSRange(location: fbLeftStart, length: fbLeftLen)) : ""

        let fbRightLen = min(64, max(0, totalLen - clampedEnd))
        let rightStr = fbRightLen > 0 ? nsText.substring(with: NSRange(location: clampedEnd, length: fbRightLen)) : ""

        axContextCache = CachedAXContext(timestamp: now, bundleId: bundleId, left: leftStr, right: rightStr)
        return (leftStr, rightStr)
    }

    private func cancelIdleRerankTimer() {
        idleRerankGeneration &+= 1
        idleRerankClientObj = nil
        if let timer = idleRerankTimer {
            idleRerankTimer = nil
            if Thread.isMainThread {
                timer.invalidate()
            } else {
                DispatchQueue.main.async {
                    timer.invalidate()
                }
            }
        }
    }

    private func scheduleIdleRerankTimer(client sender: Any?) {
        cancelIdleRerankTimer()
        guard !IsSecureEventInputEnabled() else { return }
        let config = YaimeSharedEngine.shared.getCachedConfig()
        guard config.neural_reranker_enabled, YaimeSharedEngine.shared.getRerankerInfo().ready else {
            return
        }
        let expectedGen = idleRerankGeneration
        let clientObj = sender as AnyObject?
        idleRerankClientObj = clientObj

        let scheduleOnMain = { [weak self, weak clientObj] in
            guard let self = self, self.idleRerankGeneration == expectedGen else { return }
            let timer = Timer(timeInterval: Self.idleRerankDelaySeconds, repeats: false) { [weak self, weak clientObj] _ in
                guard let self = self, self.idleRerankGeneration == expectedGen else { return }
                self.idleRerankTimer = nil
                guard !IsSecureEventInputEnabled(), self.session.hasPreedit() else { return }
                let activeClient = (clientObj ?? self.idleRerankClientObj) as? IMKTextInput
                let (leftCtx, rightCtx) = self.extractSurroundingContext(from: activeClient)
                guard let job = self.session.prepareIdleRerank(leftContext: leftCtx, rightContext: rightCtx) else {
                    return
                }
                Self.rerankQueue.async { [weak self, weak clientObj] in
                    YaimeSessionClient.runIdleRerankJob(job)
                    DispatchQueue.main.async { [weak self, weak clientObj] in
                        guard let self = self,
                              self.idleRerankGeneration == expectedGen,
                              !IsSecureEventInputEnabled(),
                              self.session.hasPreedit(),
                              let targetClient = (clientObj ?? self.idleRerankClientObj) as? IMKTextInput
                        else {
                            YaimeSessionClient.freeIdleRerankJob(job)
                            return
                        }
                        let rrResp = self.session.finishIdleRerank(job)
                        if rrResp.handled && !rrResp.preedit.isEmpty {
                            self.applyEngineResponse(rrResp, client: targetClient)
                        }
                    }
                }
            }
            self.idleRerankTimer = timer
            RunLoop.main.add(timer, forMode: .common)
        }

        if Thread.isMainThread {
            scheduleOnMain()
        } else {
            DispatchQueue.main.async(execute: scheduleOnMain)
        }
    }

    private func commitPendingPreedit(to sender: Any?, fetchContext: Bool = true) {
        let (leftCtx, rightCtx) = fetchContext
            ? extractSurroundingContext(from: sender as? IMKTextInput)
            : (nil, nil)
        let resp = session.forceCommit(leftContext: leftCtx, rightContext: rightCtx)
        if let metrics = resp.commit_metrics {
            AnalyticsManager.shared.recordCommitMetrics(metrics)
        }
        if !resp.committed.isEmpty, let client = sender as? IMKTextInput {
            _ = yaime_safe_imk_insert_text(
                client as AnyObject,
                client.bundleIdentifier(),
                resp.committed as NSString,
                NSRange(location: NSNotFound, length: NSNotFound)
            )
        }
    }

    private func applyEngineResponse(_ resp: EngineResponseModel, client sender: Any?) {
        if let metrics = resp.commit_metrics {
            AnalyticsManager.shared.recordCommitMetrics(metrics)
        }
        guard let client = sender as? IMKTextInput else { return }
        let bundleId = client.bundleIdentifier()

        if !resp.committed.isEmpty {
            _ = yaime_safe_imk_insert_text(
                client as AnyObject,
                bundleId,
                resp.committed as NSString,
                NSRange(location: NSNotFound, length: NSNotFound)
            )
        }

        if !resp.preedit.isEmpty {
            AppUpdateInstaller.shared.setPreeditActive(true)
            let nsPreedit = resp.preedit as NSString
            let totalLen = nsPreedit.length
            let isClauseSelection = resp.show_panel || resp.mode_badge == "あ 候補選択"
            let attr = NSMutableAttributedString(string: resp.preedit)
            if totalLen > 0 {
                let fullRange = NSRange(location: 0, length: totalLen)
                var baseAttrs = (self.mark(forStyle: Int(kTSMHiliteConvertedText), at: fullRange) as? [NSAttributedString.Key: Any]) ?? [:]
                if baseAttrs[.underlineStyle] == nil {
                    baseAttrs[.underlineStyle] = NSNumber(value: NSUnderlineStyle.single.rawValue)
                }
                if baseAttrs[.underlineColor] == nil {
                    baseAttrs[.underlineColor] = NSColor.secondaryLabelColor
                }
                attr.setAttributes(baseAttrs, range: fullRange)
            }
            var focusedRange = NSRange(location: totalLen, length: 0)
            for (segIdx, clause) in resp.clauses.enumerated() {
                let start = max(0, min(clause.start_utf16, totalLen))
                let len = max(0, min(clause.len_utf16, totalLen - start))
                guard len > 0 else { continue }
                let range = NSRange(location: start, length: len)
                let isSelectedClause = isClauseSelection && clause.focused
                let style = Int(isSelectedClause ? kTSMHiliteSelectedConvertedText : kTSMHiliteConvertedText)
                var attrs = (self.mark(forStyle: style, at: range) as? [NSAttributedString.Key: Any]) ?? [:]
                attrs[.underlineStyle] = NSNumber(value: isSelectedClause ? NSUnderlineStyle.thick.rawValue : NSUnderlineStyle.single.rawValue)
                if attrs[.underlineColor] == nil {
                    attrs[.underlineColor] = isSelectedClause ? NSColor.labelColor : NSColor.secondaryLabelColor
                }
                attrs[.markedClauseSegment] = NSNumber(value: segIdx)
                attr.setAttributes(attrs, range: range)
                if isSelectedClause {
                    focusedRange = range
                }
            }
            _ = yaime_safe_imk_set_marked_text(
                client as AnyObject,
                bundleId,
                attr,
                isClauseSelection ? focusedRange : NSRange(location: totalLen, length: 0),
                NSRange(location: NSNotFound, length: NSNotFound)
            )
        } else if resp.committed.isEmpty {
            AppUpdateInstaller.shared.setPreeditActive(false)
            // Only clear marked text explicitly when clearing without a preceding insertText.
            _ = yaime_safe_imk_set_marked_text(
                client as AnyObject,
                bundleId,
                "" as NSString,
                NSRange(location: 0, length: 0),
                NSRange(location: NSNotFound, length: NSNotFound)
            )
        } else {
            AppUpdateInstaller.shared.setPreeditActive(false)
        }

        let focusedIdx = resp.clauses.first(where: { $0.focused })?.start_utf16 ?? 0
        var lineRect = CGRect.zero
        _ = yaime_safe_imk_attributes_for_char_index(client as AnyObject, bundleId, UInt(max(0, focusedIdx)), &lineRect)
        if lineRect == .zero {
            _ = yaime_safe_imk_attributes_for_char_index(client as AnyObject, bundleId, 0, &lineRect)
        }
        let hasValidCursorRect = lineRect != .zero
        if !hasValidCursorRect {
            let mouse = NSEvent.mouseLocation
            lineRect = NSRect(x: mouse.x, y: mouse.y - 20, width: 1, height: 20)
        }

        updateAuxiliaryPanelsSync(
            response: resp,
            cursorRect: lineRect,
            hasValidCursorRect: hasValidCursorRect,
            client: client
        )
    }

    private func updateAuxiliaryPanelsSync(
        response: EngineResponseModel,
        cursorRect: NSRect,
        hasValidCursorRect: Bool,
        client: IMKTextInput?
    ) {
        let clientObj: AnyObject? = client as AnyObject?
        let performUpdate = { [weak self, weak clientObj] in
            MainActor.assumeIsolated {
                guard let self = self else {
                    CandidateWindowController.shared.hide()
                    CorrectionBadgeController.shared.hide()
                    GhostChipController.shared.hide()
                    return
                }
                let candidateShown = response.show_panel && !response.candidates.isEmpty
                CandidateWindowController.shared.update(response: response, cursorRect: cursorRect) { [weak self] clickedIdx in
                    guard let self = self else { return }
                    self.cancelIdleRerankTimer()
                    self.cancelGhostTimersAndHide(dismissInSession: true)
                    let activeClient = clientObj as? IMKTextInput
                    let (leftCtx, rightCtx) = self.extractSurroundingContext(from: activeClient)
                    let clickResp = self.session.selectCandidate(
                        pageLocalIndex: clickedIdx,
                        leftContext: leftCtx,
                        rightContext: rightCtx
                    )
                    self.applyEngineResponse(clickResp, client: activeClient)
                }
                let correctionShown = !candidateShown
                    && hasValidCursorRect
                    && !response.preedit.isEmpty
                    && response.correction_notice != nil
                if correctionShown, let notice = response.correction_notice {
                    CorrectionBadgeController.shared.update(notice: notice, cursorRect: cursorRect)
                } else {
                    CorrectionBadgeController.shared.hide()
                }

                if !candidateShown,
                   !correctionShown,
                   hasValidCursorRect,
                   !response.preedit.isEmpty,
                   !IsSecureEventInputEnabled(),
                   let ghost = response.ghost {
                    if self.displayedGhostId == ghost.id {
                        self.lastGhostRect = cursorRect
                        self.lastGhostModel = ghost
                        if !GhostChipController.shared.update(
                            ghost: ghost,
                            cursorRect: cursorRect,
                            armed: self.displayedGhostArmed,
                            owner: self.ghostOwnerToken
                        ) {
                            self.cancelGhostTimersAndHide(dismissInSession: true)
                        }
                    } else if self.pendingGhostId == ghost.id {
                        self.lastGhostRect = cursorRect
                        self.lastGhostModel = ghost
                        self.scheduleGhostShowTimer(for: ghost)
                    } else {
                        self.cancelGhostTimersAndHide(dismissInSession: false)
                        self.pendingGhostId = ghost.id
                        self.lastGhostModel = ghost
                        self.lastGhostRect = cursorRect
                        self.scheduleGhostShowTimer(for: ghost)
                    }
                } else {
                    self.cancelGhostTimersAndHide(dismissInSession: !response.preedit.isEmpty)
                }
            }
        }
        if Thread.isMainThread {
            performUpdate()
        } else {
            DispatchQueue.main.async(execute: performUpdate)
        }
    }

    private func cancelGhostTimersAndHide(dismissInSession: Bool) {
        ghostGeneration &+= 1
        pendingGhostId = nil
        displayedGhostId = nil
        displayedGhostSince = nil
        displayedGhostArmed = false
        lastGhostModel = nil
        lastGhostRect = .zero
        if !dismissInSession || !session.hasPreedit() {
            lastCountedShownGhostId = nil
        }
        if let timer = ghostTimer {
            ghostTimer = nil
            if Thread.isMainThread {
                timer.invalidate()
            } else {
                DispatchQueue.main.async {
                    timer.invalidate()
                }
            }
        }
        if dismissInSession {
            session.dismissGhost()
        }
        let owner = ghostOwnerToken
        let hideBlock: @MainActor () -> Void = {
            GhostChipController.shared.hide(ifOwner: owner)
        }
        if Thread.isMainThread {
            MainActor.assumeIsolated(hideBlock)
        } else {
            DispatchQueue.main.async {
                MainActor.assumeIsolated(hideBlock)
            }
        }
    }

    private func scheduleGhostShowTimer(for ghost: GhostSuggestionModel) {
        ghostGeneration &+= 1
        if let existing = ghostTimer {
            existing.invalidate()
            ghostTimer = nil
        }
        let expectedGen = ghostGeneration
        let targetId = ghost.id
        let timer = Timer(timeInterval: Self.ghostShowDelaySeconds, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self = self,
                      self.ghostGeneration == expectedGen,
                      self.pendingGhostId == targetId,
                      !IsSecureEventInputEnabled(),
                      self.session.hasPreedit(),
                      let latestModel = self.lastGhostModel,
                      latestModel.id == targetId else {
                    return
                }
                self.ghostTimer = nil
                self.pendingGhostId = nil
                if GhostChipController.shared.update(
                    ghost: latestModel,
                    cursorRect: self.lastGhostRect,
                    armed: false,
                    owner: self.ghostOwnerToken
                ) {
                    self.displayedGhostId = targetId
                    self.displayedGhostSince = CFAbsoluteTimeGetCurrent()
                    self.displayedGhostArmed = false
                    if self.lastCountedShownGhostId != targetId {
                        AnalyticsManager.shared.recordGhostShown()
                        self.lastCountedShownGhostId = targetId
                    }
                    self.scheduleGhostArmTimer(for: targetId)
                } else {
                    self.cancelGhostTimersAndHide(dismissInSession: true)
                }
            }
        }
        self.ghostTimer = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    private func scheduleGhostArmTimer(for ghostId: UInt32) {
        ghostGeneration &+= 1
        if let existing = ghostTimer {
            existing.invalidate()
            ghostTimer = nil
        }
        let expectedGen = ghostGeneration
        let timer = Timer(timeInterval: Self.ghostArmDelaySeconds, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self = self,
                      self.ghostGeneration == expectedGen,
                      self.displayedGhostId == ghostId,
                      !IsSecureEventInputEnabled(),
                      self.session.hasPreedit() else {
                    return
                }
                self.ghostTimer = nil
                if self.session.armGhost(id: ghostId) {
                    self.displayedGhostArmed = true
                    GhostChipController.shared.setArmed(true)
                    self.scheduleGhostAutoHideTimer(for: ghostId)
                } else {
                    self.cancelGhostTimersAndHide(dismissInSession: true)
                }
            }
        }
        self.ghostTimer = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    private func scheduleGhostAutoHideTimer(for ghostId: UInt32) {
        ghostGeneration &+= 1
        if let existing = ghostTimer {
            existing.invalidate()
            ghostTimer = nil
        }
        let expectedGen = ghostGeneration
        let timer = Timer(timeInterval: Self.ghostAutoHideSeconds, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self = self,
                      self.ghostGeneration == expectedGen,
                      self.displayedGhostId == ghostId else {
                    return
                }
                self.ghostTimer = nil
                self.cancelGhostTimersAndHide(dismissInSession: true)
            }
        }
        self.ghostTimer = timer
        RunLoop.main.add(timer, forMode: .common)
    }
}
