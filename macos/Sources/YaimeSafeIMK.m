#import "YaimeSafeIMK.h"
#import <InputMethodKit/InputMethodKit.h>
#import <os/lock.h>

static os_unfair_lock g_counters_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableDictionary<NSString *, NSMutableDictionary<NSString *, NSMutableDictionary<NSString *, NSNumber *> *> *> *g_counters = nil;
static const NSUInteger kMaxTrackedBundles = 64;

static NSString *safe_bundle_key(NSString * _Nullable bundleId) {
    if (bundleId == nil || bundleId.length == 0) {
        return @"unknown";
    }
    return bundleId.length > 128 ? [bundleId substringToIndex:128] : bundleId;
}

static void record_counter(NSString * _Nullable bundleId, NSString *selector, BOOL isException) {
    NSString *bkey = safe_bundle_key(bundleId);
    os_unfair_lock_lock(&g_counters_lock);
    if (g_counters == nil) {
        g_counters = [NSMutableDictionary dictionary];
    }
    NSMutableDictionary *bySel = g_counters[bkey];
    if (bySel == nil) {
        if (g_counters.count >= kMaxTrackedBundles) {
            bkey = @"other";
            bySel = g_counters[bkey];
        }
        if (bySel == nil) {
            bySel = [NSMutableDictionary dictionary];
            g_counters[bkey] = bySel;
        }
    }
    NSMutableDictionary *entry = bySel[selector];
    if (entry == nil) {
        entry = [@{ @"exceptions": @0, @"nils": @0 } mutableCopy];
        bySel[selector] = entry;
    }
    NSString *field = isException ? @"exceptions" : @"nils";
    NSUInteger next = [entry[field] unsignedIntegerValue] + 1;
    entry[field] = @(next);
    os_unfair_lock_unlock(&g_counters_lock);
}

NSRange yaime_safe_imk_marked_range(id client, NSString * _Nullable bundleId) {
    if (client == nil || ![client respondsToSelector:@selector(markedRange)]) {
        return NSMakeRange(NSNotFound, 0);
    }
    @try {
        return [(id<IMKTextInput>)client markedRange];
    } @catch (NSException * _unused) {
        (void)_unused;
        record_counter(bundleId, @"markedRange", YES);
        return NSMakeRange(NSNotFound, 0);
    }
}

NSRange yaime_safe_imk_selected_range(id client, NSString * _Nullable bundleId) {
    if (client == nil || ![client respondsToSelector:@selector(selectedRange)]) {
        return NSMakeRange(NSNotFound, 0);
    }
    @try {
        return [(id<IMKTextInput>)client selectedRange];
    } @catch (NSException * _unused) {
        (void)_unused;
        record_counter(bundleId, @"selectedRange", YES);
        return NSMakeRange(NSNotFound, 0);
    }
}

NSInteger yaime_safe_imk_length(id client, NSString * _Nullable bundleId) {
    if (client == nil || ![client respondsToSelector:@selector(length)]) {
        return -1;
    }
    @try {
        return [(id<IMKTextInput>)client length];
    } @catch (NSException * _unused) {
        (void)_unused;
        record_counter(bundleId, @"length", YES);
        return -1;
    }
}

NSAttributedString * _Nullable yaime_safe_imk_attributed_substring(
    id client,
    NSString * _Nullable bundleId,
    NSRange range,
    BOOL clampToLength
) {
    if (client == nil || ![client respondsToSelector:@selector(attributedSubstringFromRange:)]) {
        return nil;
    }
    NSRange target = range;
    if (target.location == NSNotFound || target.length == 0) {
        return nil;
    }
    BOOL disableClamp = [[NSUserDefaults standardUserDefaults] boolForKey:@"YAIMEDisableSafeIMKClamp"];
    if (clampToLength && !disableClamp) {
        NSInteger docLen = yaime_safe_imk_length(client, bundleId);
        if (docLen >= 0) {
            NSUInteger ulen = (NSUInteger)docLen;
            if (target.location >= ulen) {
                return nil;
            }
            NSUInteger maxAvail = ulen - target.location;
            if (target.length > maxAvail) {
                target.length = maxAvail;
            }
            if (target.length == 0) {
                return nil;
            }
        }
    }
    @try {
        NSAttributedString *res = [(id<IMKTextInput>)client attributedSubstringFromRange:target];
        if (res == nil) {
            record_counter(bundleId, @"attributedSubstringFromRange", NO);
        }
        return res;
    } @catch (NSException * _unused) {
        (void)_unused;
        record_counter(bundleId, @"attributedSubstringFromRange", YES);
        return nil;
    }
}

BOOL yaime_safe_imk_insert_text(
    id client,
    NSString * _Nullable bundleId,
    id string,
    NSRange replacementRange
) {
    if (client == nil || ![client respondsToSelector:@selector(insertText:replacementRange:)]) {
        return NO;
    }
    @try {
        [(id<IMKTextInput>)client insertText:string replacementRange:replacementRange];
        return YES;
    } @catch (NSException * _unused) {
        (void)_unused;
        record_counter(bundleId, @"insertText", YES);
        return NO;
    }
}

BOOL yaime_safe_imk_set_marked_text(
    id client,
    NSString * _Nullable bundleId,
    id string,
    NSRange selectionRange,
    NSRange replacementRange
) {
    if (client == nil || ![client respondsToSelector:@selector(setMarkedText:selectionRange:replacementRange:)]) {
        return NO;
    }
    @try {
        [(id<IMKTextInput>)client setMarkedText:string selectionRange:selectionRange replacementRange:replacementRange];
        return YES;
    } @catch (NSException * _unused) {
        (void)_unused;
        record_counter(bundleId, @"setMarkedText", YES);
        return NO;
    }
}

NSDictionary * _Nullable yaime_safe_imk_attributes_for_char_index(
    id client,
    NSString * _Nullable bundleId,
    NSUInteger index,
    CGRect *lineHeightRect
) {
    if (lineHeightRect != NULL) {
        *lineHeightRect = CGRectZero;
    }
    if (client == nil || ![client respondsToSelector:@selector(attributesForCharacterIndex:lineHeightRectangle:)]) {
        return nil;
    }
    @try {
        NSRect rect = NSZeroRect;
        NSDictionary *res = [(id<IMKTextInput>)client attributesForCharacterIndex:index lineHeightRectangle:&rect];
        if (lineHeightRect != NULL) {
            *lineHeightRect = rect;
        }
        if (res == nil) {
            record_counter(bundleId, @"attributesForCharacterIndex", NO);
        }
        return res;
    } @catch (NSException * _unused) {
        (void)_unused;
        record_counter(bundleId, @"attributesForCharacterIndex", YES);
        if (lineHeightRect != NULL) {
            *lineHeightRect = CGRectZero;
        }
        return nil;
    }
}

NSString *yaime_safe_imk_counters_json(void) {
    NSDictionary *snapshot = nil;
    os_unfair_lock_lock(&g_counters_lock);
    if (g_counters != nil && g_counters.count > 0) {
        NSMutableDictionary *copy = [NSMutableDictionary dictionaryWithCapacity:g_counters.count];
        [g_counters enumerateKeysAndObjectsUsingBlock:^(NSString *bkey, NSMutableDictionary *bySel, BOOL *stop) {
            (void)stop;
            NSMutableDictionary *selCopy = [NSMutableDictionary dictionaryWithCapacity:bySel.count];
            [bySel enumerateKeysAndObjectsUsingBlock:^(NSString *sel, NSMutableDictionary *entry, BOOL *stop2) {
                (void)stop2;
                selCopy[sel] = [entry copy];
            }];
            copy[bkey] = selCopy;
        }];
        snapshot = copy;
    } else {
        snapshot = @{};
    }
    os_unfair_lock_unlock(&g_counters_lock);
    NSError *err = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:snapshot options:NSJSONWritingSortedKeys error:&err];
    if (data == nil || err != nil) {
        return @"{}";
    }
    return [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] ?: @"{}";
}

void yaime_safe_imk_reset_counters(void) {
    os_unfair_lock_lock(&g_counters_lock);
    [g_counters removeAllObjects];
    os_unfair_lock_unlock(&g_counters_lock);
}
