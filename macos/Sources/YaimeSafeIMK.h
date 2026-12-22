#ifndef YAIME_SAFE_IMK_H
#define YAIME_SAFE_IMK_H

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>

NS_ASSUME_NONNULL_BEGIN

NSRange yaime_safe_imk_marked_range(id client, NSString * _Nullable bundleId);
NSRange yaime_safe_imk_selected_range(id client, NSString * _Nullable bundleId);
NSInteger yaime_safe_imk_length(id client, NSString * _Nullable bundleId);
NSAttributedString * _Nullable yaime_safe_imk_attributed_substring(
    id client,
    NSString * _Nullable bundleId,
    NSRange range,
    BOOL clampToLength
);
BOOL yaime_safe_imk_insert_text(
    id client,
    NSString * _Nullable bundleId,
    id string,
    NSRange replacementRange
);
BOOL yaime_safe_imk_set_marked_text(
    id client,
    NSString * _Nullable bundleId,
    id string,
    NSRange selectionRange,
    NSRange replacementRange
);
NSDictionary * _Nullable yaime_safe_imk_attributes_for_char_index(
    id client,
    NSString * _Nullable bundleId,
    NSUInteger index,
    CGRect *lineHeightRect
);
/// Returns a JSON string containing ONLY `{bundle_id: {selector: {exceptions, nils}}}`.
/// Contains zero user text and zero exception reason strings.
NSString *yaime_safe_imk_counters_json(void);
void yaime_safe_imk_reset_counters(void);

NS_ASSUME_NONNULL_END

#endif
