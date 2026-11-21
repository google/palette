"""ReInsPIRe wire parameters; all heights are physical color-table heights."""
import math

PROFILE_ID = "centered-g17-q40_42-a25_26-b18-v1"
DEGREE = 2048
KEY_BYTES = 53248
PACKING_DIGIT_BITS = 17
PACKING_DIGITS = 2
QUERY_THRESHOLD = 4096
MASK_THRESHOLD = 32768
BODY_BITS = 18


def selector_bits(max_rows):
    return 40 if max_rows <= QUERY_THRESHOLD else 42


def mask_bits(max_rows):
    return 25 if max_rows <= MASK_THRESHOLD else 26


def response_bytes(max_rows):
    return DEGREE * (mask_bits(max_rows) + BODY_BITS) // 8


def hop_bytes(k, p, width):
    lo, extra = divmod(int(k), int(p))
    height = lo + bool(extra)
    bits = selector_bits(height)
    up = KEY_BYTES + (p-extra)*math.ceil(lo*bits/8) + extra*math.ceil((lo+1)*bits/8)
    reply = response_bytes(height)
    return up, reply * math.ceil(p*math.ceil(width/2)/DEGREE)
