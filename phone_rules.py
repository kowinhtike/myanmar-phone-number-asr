# ==============================================================================
# phone_rules.py — Pure-Python (no torch) Myanmar phone-number ASR rules
#
# Shared by the PyTorch pipeline (asr_utils.py / predict.py) and the standalone
# ONNX runtime (predict_onnx.py), so both paths decode with EXACTLY the same
# token tables, constrained-CTC vocabulary and digit parser.
#
#   digit syllables -> 21-token constrained CTC set -> tokens_to_digits() ->
#   validate_phone() (09xxxxxxxxx)
# ==============================================================================
import re

SAMPLE_RATE = 16000
BLANK_ID = 0

# Exact Burmese syllable decomposition for digits 0-9 (verified against vocab.json)
DIGIT_SYLLABLES = {
    0: ["သု", "ည"],
    1: ["တစ်"],
    2: ["နှစ်"],
    3: ["သုံး"],
    4: ["လေး"],
    5: ["ငါး"],
    6: ["ခြောက်"],
    7: ["ခု", "နှစ်"],
    8: ["ရှစ်"],
    9: ["ကိုး"],
}

# Digit 7 is also commonly spoken as "ခွင်" (khwin) or "ခွန်" (khun) in Myanmar.
# Variants are matched by tokens_to_digits() and allowed during constrained CTC decoding.
DIGIT_SYLLABLE_VARIANTS = {
    7: [["ခွင်"], ["ခွန်"]],
}

# ~35% of spoken 7s use a variant; within variants, "ခွင်" dominates "ခွန်".
DIGIT7_VARIANT_PROB = 0.35          # total probability of using a variant for 7
DIGIT7_VARIANT_WEIGHTS = {"ခွင်": 0.70, "ခွန်": 0.30}

# Tokens that are digits on their own:
#   ခုနှစ် / ခွင် / ခွန် -> 7 (colloquial 7 forms)
#   ဝ   -> 0 (people often say "ဝ" for zero instead of "သုည")
#   နစ် -> 7 (formal "ခုနစ်" = ခု + နစ်; paired with ခု in tokens_to_digits)
# Only EXTRA_DIGIT_TOKENS are vocab.json tokens added to the constrained CTC set;
# "ခုနှစ်" is a merged text form that never appears as a single vocab token.
_MERGED_DIGIT_TOKENS = {"ခုနှစ်": 7, "ခွင်": 7, "ခွန်": 7, "ဝ": 0, "နစ်": 7}
EXTRA_DIGIT_TOKENS = {"ဝ": 0, "နစ်": 7}

# Spoken place-value suffixes used when people read phone digits in groups.
# The leading digit is already spoken, so the suffix only contributes trailing zeros:
#   "ကိုးငါးဆယ်"  -> ကိုး(9) ငါး(5) ဆယ် -> "950"
#   "နှစ်ရာ"      -> နှစ်(2) ရာ          -> "200"
#   "ကိုးထောင်"   -> ကိုး(9) ထောင်       -> "9000"
# These tokens are allowed during constrained CTC decoding and mapped by tokens_to_digits().
PLACE_SUFFIX_ZEROS = {"ဆယ်": "0", "ရာ": "00", "ထောင်": "000"}

# Repetition markers: "<digit> <count> <marker>" repeats the digit `count` times:
#   "ငါးနှစ်လုံး"  -> 55      "ကိုးသုံးလုံး" -> 999     "သုညသုံးလုံး" -> 000
#   "ခြောက်လေးလုံး" -> 6666   "သုံးငါးလုံး"  -> 33333   "ကိုးသုံးခါ"   -> 999
# The count digit and the repeated digit are both already in the decoded digit stream,
# so the marker collapses the last two digits into `base * count`.
REPEAT_MARKERS = {"လုံး", "ခါ"}
REPEAT_MIN_COUNT = 1
REPEAT_MAX_COUNT = 9

PHONE_RE = re.compile(r"^09\d{7,9}$")     # 09 + 7..9 digits => 9..11 digits total


# ------------------------------------------------------------------------------
# Vocab id helpers (token2id comes from base_model/vocab.json)
# ------------------------------------------------------------------------------
def digit_token_ids(token2id: dict) -> dict:
    """Map each digit 0-9 to ALL allowed vocab ids (canonical syllables + 7-variants)."""
    out, missing = {}, []
    for d, syls in DIGIT_SYLLABLES.items():
        ids = []
        for s in syls:
            if s not in token2id:
                missing.append(s)
            else:
                ids.append(token2id[s])
        for variant in DIGIT_SYLLABLE_VARIANTS.get(d, []):
            for s in variant:
                if s not in token2id:
                    missing.append(s)
                else:
                    ids.append(token2id[s])
        out[d] = ids
    if missing:
        raise KeyError(f"digit syllables missing from vocab.json: {missing}")
    return out


def allowed_ctc_token_ids(token2id: dict, blank_id: int = BLANK_ID) -> list:
    """Ids kept during constrained CTC decoding (21 tokens for our vocab):
    <blank> + every digit syllable/variant + place suffixes (ဆယ်/ရာ/ထောင်)
    + repeat markers (လုံး/ခါ) + alternate digit tokens (ဝ, နစ်)."""
    ids = {blank_id}
    for d_ids in digit_token_ids(token2id).values():
        ids.update(d_ids)
    for group, label in ((PLACE_SUFFIX_ZEROS, "place-value"),
                         (REPEAT_MARKERS, "repeat-marker"),
                         (EXTRA_DIGIT_TOKENS, "digit-variant")):
        for t in group:
            if t not in token2id:
                raise KeyError(f"{label} token missing from vocab.json: {t}")
            ids.add(token2id[t])
    return sorted(ids)


def sample_digit_syllables(digit: int, rng=None) -> list:
    """Syllables for `digit`; 7 is randomly pronounced as a variant with DIGIT7_VARIANT_PROB."""
    import random as _random
    rng = rng or _random
    if digit == 7 and rng.random() < DIGIT7_VARIANT_PROB:
        names = list(DIGIT7_VARIANT_WEIGHTS)
        weights = [DIGIT7_VARIANT_WEIGHTS[n] for n in names]
        return [rng.choices(names, weights=weights, k=1)[0]]
    return list(DIGIT_SYLLABLES[digit])


# ------------------------------------------------------------------------------
# Decoding / parsing / validation
# ------------------------------------------------------------------------------
def tokens_to_digits(tokens) -> tuple:
    """Map decoded syllable tokens -> (digit_string, unknown_tokens).

    'ခု နှစ်' (two tokens), 'ခုနှစ်' (merged text), 'ခွင်', 'ခွန်', 'ခု နစ်', 'ဝ' map to digits.
    Place-value suffixes (ဆယ်/ရာ/ထောင်) add trailing zeros after an already-spoken digit:
    'ကိုး ငါး ဆယ်' -> '950', 'နှစ် ရာ' -> '200'. A suffix with no preceding digit is unknown.
    Repetition markers (လုံး/ခါ) collapse the last two digits (base, count) into base*count:
    'ငါး နှစ် လုံး' -> '55', 'သု ည သုံး လုံး' -> '000', 'ကိုး သုံး ခါ' -> '999'.
    """
    single = {syls[0]: d for d, syls in DIGIT_SYLLABLES.items() if len(syls) == 1}
    out, unknown, i = [], [], 0
    while i < len(tokens):
        t = tokens[i]
        if t == "သု" and i + 1 < len(tokens) and tokens[i + 1] == "ည":
            out.append("0")
            i += 2
            continue
        if t == "ခု" and i + 1 < len(tokens) and tokens[i + 1] in ("နှစ်", "နစ်"):
            out.append("7")
            i += 2
            continue
        if t in _MERGED_DIGIT_TOKENS:
            out.append(str(_MERGED_DIGIT_TOKENS[t]))
            i += 1
            continue
        if t in single:
            out.append(str(single[t]))
            i += 1
            continue
        if t in PLACE_SUFFIX_ZEROS and out:
            out.append(PLACE_SUFFIX_ZEROS[t])
            i += 1
            continue
        if t in REPEAT_MARKERS and len(out) >= 2:
            count, base = int(out[-1]), out[-2]
            if REPEAT_MIN_COUNT <= count <= REPEAT_MAX_COUNT:
                del out[-2:]
                out.append(base * count)
                i += 1
                continue
        unknown.append(t)
        i += 1
    return "".join(out), unknown


def greedy_ctc_decode(ids, id2token: dict, blank_id: int = BLANK_ID) -> list:
    """CTC greedy decode: collapse consecutive repeats, drop blanks."""
    out, prev = [], -1
    for i in ids:
        if i != prev and i != blank_id:
            t = id2token.get(i)
            if t:
                out.append(t)
        prev = i
    return out


def validate_phone(digits: str) -> tuple:
    """Validate a Myanmar mobile number (09xxxxxxxxx, 9-11 digits). Returns (valid, reason)."""
    if not digits:
        return False, "no_digits"
    if not digits.isdigit():
        return False, "non_digit"
    if not digits.startswith("09"):
        return False, "missing_09_prefix"
    if len(digits) < 9:
        return False, "too_short"
    if len(digits) > 11:
        return False, "too_long"
    if not PHONE_RE.match(digits):
        return False, "bad_format"
    return True, "ok"
