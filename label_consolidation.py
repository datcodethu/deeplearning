"""UI-level AudioSet ontology consolidation and deduplication.

Applies two display-only post-processing steps without modifying raw 527-class
model probabilities or benchmark evaluation:
  1. Abstract parent suppression (hide overly broad parent tags when concrete
     child sounds are present).
  2. Semantic grouping (merge sibling/synonym labels of the same acoustic source
     into a single Vietnamese display name with max score and unioned intervals).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class ConsolidatedScore:
    label: str
    score: float
    members: tuple[str, ...] = ()


# Step 1: Abstract parent ID -> concrete descendant IDs that supersede it.
# None means "suppress whenever any concrete (non-abstract) sound is detected".
ABSTRACT_PARENTS: dict[int, frozenset[int] | None] = {
    72: frozenset(range(74, 137)),                                   # Animal
    73: frozenset(range(74, 86)),                                    # Domestic animals, pets
    86: frozenset(range(74, 108)),                                   # Livestock, farm animals, working animals
    98: frozenset(range(99, 108)),                                   # Fowl
    108: frozenset(range(109, 137)),                                 # Wild animals
    122: frozenset(range(74, 81)),                                   # Canidae, dogs, wolves
    138: frozenset((137, *range(139, 216))),                         # Musical instrument
    300: frozenset(range(301, 343)),                                 # Vehicle
    306: frozenset(range(307, 328)),                                 # Motor vehicle (road)
    328: frozenset(range(329, 335)),                                 # Rail transport
    335: frozenset(range(336, 341)),                                 # Aircraft
    343: frozenset((*range(307, 341), *range(344, 354))),            # Engine
    404: frozenset(range(384, 426)),                                 # Mechanisms
    418: frozenset(range(419, 426)),                                 # Tools
    424: frozenset((346, 347, 420, 421, 425)),                       # Power tool
    437: frozenset((*range(354, 362), 438, 439, 440)),               # Wood
    444: frozenset((*range(288, 298), *range(370, 375), *range(445, 457))),  # Liquid
    470: frozenset((439, 440, 441, 442, 443, 469)),                  # Breaking
    # Ambient/meta tags that add visual clutter when real events are present:
    500: None,                                                       # Silence
    504: None,                                                       # Sound effect
    506: None,                                                       # Inside, small room
    507: None,                                                       # Inside, large room or hall
    508: None,                                                       # Inside, public space
    509: None,                                                       # Outside, urban or manmade
    510: None,                                                       # Outside, rural or natural
    511: None,                                                       # Reverberation
    512: None,                                                       # Echo
    513: None,                                                       # Noise
    514: None,                                                       # Environmental noise
    519: None,                                                       # Cacophony
    522: None,                                                       # Throbbing
    523: None,                                                       # Vibration
    526: None,                                                       # Field recording
}

ALL_ABSTRACT_IDS: frozenset[int] = frozenset(ABSTRACT_PARENTS)


# Step 2: Disjoint semantic clusters for environmental & common AudioSet sounds.
SEMANTIC_GROUPS: tuple[tuple[str, frozenset[int]], ...] = (
    ('Tiếng chó sủa', frozenset((74, 75, 76, 77, 78, 79, 80))),
    ('Tiếng mèo kêu', frozenset((81, 82, 83, 84, 85))),
    ('Tiếng chim hót', frozenset(range(111, 122))),
    ('Tiếng mưa', frozenset((289, 290, 291))),
    ('Tiếng sấm sét', frozenset((286, 287))),
    ('Tiếng nước chảy / rót nước', frozenset((
        288, 292, 293, 294, 295, 297, 370, 371, 372, 374,
        445, 446, 448, 449, 450, 451, 452, 453, 454,
    ))),
    ('Tiếng gió', frozenset((283, 284, 285))),
    ('Còi xe ưu tiên / cứu thương', frozenset((322, 323, 324, 325, 396, 397))),
    ('Còi ô tô / xe cộ', frozenset((308, 309, 310, 318, 401))),
    ('Tiếng gõ bàn phím', frozenset((384, 385, 386))),
    ('Tiếng kính vỡ', frozenset((441, 442, 443))),
    ('Chuông báo thức / chuông reo', frozenset((
        200, 201, 202, 203, 205, 355, 356, 388, 390, 391, 395, 398, 399, 400, 481, 483,
    ))),
    ('Tiếng vỗ tay', frozenset((61, 63, 67))),
    ('Tiếng em bé khóc', frozenset((22, 23, 24, 25))),
    ('Tiếng bước chân', frozenset((51, 52, 53))),
    ('Giọng nói', frozenset((0, 1, 2, 3, 4, 5, 6, 7, 15, 68))),
    ('Tiếng cười', frozenset((16, 17, 18, 19, 20, 21))),
    ('Tiếng la hét', frozenset((8, 9, 10, 11, 12, 13, 14))),
    ('Âm nhạc', frozenset((27, 28, 32, 33, 34, 35, 36, 37, 137, *range(216, 283)))),
    ('Tiếng tàu hỏa', frozenset((329, 330, 331, 332, 333, 334))),
    ('Tiếng máy bay', frozenset((336, 337, 338, 339, 340))),
    ('Tiếng xe cộ / giao thông', frozenset((307, 312, 313, 314, 315, 316, 317, 321, 326, 327))),
    ('Tiếng nổ / pháo', frozenset((426, 427, 428, 429, 430, 432, 433, 434, 435, 436))),
    ('Tiếng gõ / va đập', frozenset((358, 359, 360, 460, 461, 466, 467, 468, 469))),
    ('Tiếng đồng hồ tích tắc', frozenset((406, 407, 408))),
    ('Tiếng lửa cháy', frozenset((298, 299))),
    ('Tiếng côn trùng', frozenset((126, 127, 128, 129, 130, 131))),
    ('Tiếng gà / gia cầm', frozenset((99, 100, 101, 102, 103, 104, 105, 106, 107))),
    ('Tiếng ngựa', frozenset((87, 88, 89))),
    ('Tiếng bò / dê / cừu', frozenset((90, 91, 95, 96, 97))),
)

ID_TO_GROUP: dict[int, str] = {}
for _group_name, _group_ids in SEMANTIC_GROUPS:
    for _label_id in _group_ids:
        if _label_id in ID_TO_GROUP:
            raise ValueError(f'AudioSet ID {_label_id} bị trùng giữa hai nhóm ngữ nghĩa.')
        ID_TO_GROUP[_label_id] = _group_name


def _keep_after_suppression(qualified: list[tuple[int, str, float]]) -> list[tuple[int, str, float]]:
    present_ids = {idx for idx, _, _ in qualified}
    has_concrete = bool(present_ids - ALL_ABSTRACT_IDS)
    kept = []
    for idx, label, score in qualified:
        if idx in ABSTRACT_PARENTS:
            children = ABSTRACT_PARENTS[idx]
            if children is None:
                if has_concrete:
                    continue
            elif present_ids & children:
                continue
        kept.append((idx, label, score))
    return kept


def consolidate_scores(qualified: list[tuple[int, str, float]]) -> list[ConsolidatedScore]:
    """Suppress abstract parents and group semantic siblings for Top-K display."""
    if not qualified:
        return []
    kept = _keep_after_suppression(qualified)
    grouped: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for idx, label, score in kept:
        display_name = ID_TO_GROUP.get(idx, label)
        grouped[display_name].append((score, label))

    results: list[ConsolidatedScore] = []
    for display_name, items in grouped.items():
        items.sort(key=lambda pair: -pair[0])
        peak = items[0][0]
        # Keep up to 3 representative raw member labels for optional subtle hint.
        seen: list[str] = []
        for _, raw_label in items:
            if raw_label not in seen:
                seen.append(raw_label)
            if len(seen) == 3:
                break
        members = tuple(seen) if len(items) > 1 or seen[0] != display_name else ()
        results.append(ConsolidatedScore(display_name, peak, members))
    results.sort(key=lambda item: -item.score)
    return results


def consolidate_intervals(
    qualified: list[tuple[int, str, float]],
    raw_intervals,
):
    """Yield deduplicated, union-merged (label, start, end, score, members) intervals.

    `raw_intervals` is an iterable of `(index, label, start, end, score)`.
    """
    if not qualified:
        return
    kept = _keep_after_suppression(qualified)
    kept_ids = {idx for idx, _, _ in kept}
    if not kept_ids:
        return

    # Determine display order and representative member names per group.
    summary = consolidate_scores(qualified)
    order = {item.label: rank for rank, item in enumerate(summary)}
    member_map = {item.label: item.members for item in summary}

    per_group: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for idx, label, start, end, score in raw_intervals:
        if idx not in kept_ids:
            continue
        display_name = ID_TO_GROUP.get(idx, label)
        per_group[display_name].append((start, end, score))

    for display_name in sorted(per_group, key=lambda name: order.get(name, 10**9)):
        spans = sorted(per_group[display_name], key=lambda item: (item[0], item[1]))
        merged_start, merged_end, merged_score = spans[0]
        members = member_map.get(display_name, ())
        for start, end, score in spans[1:]:
            if start <= merged_end + 1e-5:
                merged_end = max(merged_end, end)
                merged_score = max(merged_score, score)
            else:
                yield display_name, merged_start, merged_end, merged_score, members
                merged_start, merged_end, merged_score = start, end, score
        yield display_name, merged_start, merged_end, merged_score, members
